"""Where the per-pixel input uncertainty (1-sigma map) comes from.

Input-uncertainty propagation is OFF unless explicitly requested
(``input_sigma="on"`` / ``"auto"`` in :func:`midas_peakfit.orchestrator.run`,
``--input-sigma`` on the CLI, ``--uq`` on ``midas-pipeline run``). When it is
on, :func:`resolve_sigma_source` decides where the sigma comes from, in this
order:

1. an explicit scalar: ``sigma_const`` (1-sigma counts) or
   ``abs_error_bound`` (a compressor's absolute bound; sigma = eb/sqrt(3));
2. an explicit file ``sigma_file``:

   * HDF5 (``.h5 .hdf5 .hdf .nxs .nx5``): dataset ``sigma_dataset``
     (default ``exchange/sigma``),
   * NumPy ``.npy`` (memory-mapped) or ``.npz`` (array ``sigma_dataset``,
     default ``sigma``, or the only array in the file);

3. the data archive itself: dataset ``sigma_dataset`` (default
   ``exchange/sigma``);
4. a scalar attribute on the archive's ``exchange/data``: ``sigma_const`` or
   ``abs_error_bound``.

The array must hold the 1-sigma of every pixel in the same raw layout and
units as ``exchange/data`` (counts, before dark/flood correction, no flips),
with exactly its shape ``(nFrames, NrPixelsZ, NrPixelsY)``: sigma frame ``i``
belongs to data frame ``i``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

DEFAULT_DATASET = "exchange/sigma"
DEFAULT_NPZ_KEY = "sigma"
_H5_EXT = (".h5", ".hdf5", ".hdf", ".nxs", ".nx5")


def _kind_of(path: str) -> str:
    low = path.lower()
    if low.endswith(_H5_EXT):
        return "h5"
    if low.endswith(".npy"):
        return "npy"
    if low.endswith(".npz"):
        return "npz"
    raise ValueError(
        f"sigma file {path!r}: unsupported format; use HDF5 (.h5/.hdf5/.hdf/"
        f".nxs/.nx5) or NumPy (.npy/.npz)")


@dataclass
class SigmaSource:
    """A picklable handle on the 1-sigma map; opens its file lazily per process."""

    kind: str                      # const | zarr (the archive) | h5 | npy | npz
    path: str = ""
    dataset: str = ""
    const: float = 0.0
    shape: Tuple[int, ...] = ()
    model: str = ""
    _h: Any = field(default=None, repr=False, compare=False)
    _arr: Any = field(default=None, repr=False, compare=False)

    # -- pickling: never ship an open handle to a worker ------------------
    def __getstate__(self):
        d = dict(self.__dict__)
        d["_h"] = None
        d["_arr"] = None
        return d

    def describe(self) -> str:
        if self.kind == "const":
            return f"uniform sigma {self.const:g} counts ({self.model})"
        where = self.path + (f":{self.dataset}" if self.dataset else "")
        return f"{self.kind} {where} shape {tuple(self.shape)}"

    def close(self) -> None:
        h = self._h
        self._h = None
        self._arr = None
        try:
            if self.kind == "zarr" and h is not None:
                h[0].close()
            elif self.kind == "h5" and h is not None:
                h.close()
        except Exception:
            pass

    reopen = close   # next access opens a fresh handle

    def _array(self):
        """The array-like (supports ``[i]`` and ``.shape``) for this source."""
        if self._arr is not None:
            return self._arr
        if self.kind == "zarr":
            import zarr
            if Path(self.path).is_dir():
                store, self._h = self.path, None
            else:
                store = zarr.ZipStore(self.path, mode="r")
                self._h = (store,)
            self._arr = zarr.open_group(store=store, mode="r")[self.dataset]
        elif self.kind == "h5":
            import h5py
            self._h = h5py.File(self.path, "r")
            self._arr = self._h[self.dataset]
        elif self.kind == "npy":
            self._arr = np.load(self.path, mmap_mode="r")
        elif self.kind == "npz":
            with np.load(self.path) as z:
                self._arr = np.asarray(z[self.dataset])
        else:
            raise ValueError(f"no array for sigma source kind {self.kind!r}")
        return self._arr

    def frame(self, idx: int, shape=None) -> np.ndarray:
        """Raw-layout 1-sigma frame for archive frame index ``idx`` (float64)."""
        if self.kind == "const":
            if shape is None:
                raise ValueError("const sigma source needs the frame shape")
            return np.full(shape, self.const, dtype=np.float64)
        return np.asarray(self._array()[idx], dtype=np.float64)


def _probe_shape(src: SigmaSource) -> Tuple[int, ...]:
    shp = tuple(int(x) for x in src._array().shape)
    src.close()
    return shp


def _npz_key(path: str, key: Optional[str]) -> str:
    with np.load(path) as z:
        names = list(z.files)
    if key:
        if key not in names:
            raise KeyError(f"sigma file {path!r} has no array {key!r}; it has {names}")
        return key
    if DEFAULT_NPZ_KEY in names:
        return DEFAULT_NPZ_KEY
    if len(names) == 1:
        return names[0]
    raise KeyError(f"sigma file {path!r} holds {names}; pass the array name "
                   f"(--sigma-dataset)")


def _check_shape(shp, data_shape, where: str) -> None:
    data_shape = tuple(int(x) for x in data_shape)
    if tuple(shp) == data_shape:
        return
    raise ValueError(
        f"sigma map {where} has shape {tuple(shp)}; it must match exchange/data "
        f"{data_shape} (nFrames, NrPixelsZ, NrPixelsY), one sigma frame per data "
        f"frame in the raw layout")


def resolve_sigma_source(
    data_file: str,
    data_shape,
    archive_attrs: dict,
    archive_has: callable,
    *,
    sigma_file: Optional[str] = None,
    sigma_dataset: Optional[str] = None,
    sigma_const: Optional[float] = None,
    abs_error_bound: Optional[float] = None,
) -> Optional[SigmaSource]:
    """Pick the sigma source (see module docstring); ``None`` if none is found.

    ``archive_attrs``: attributes of the archive's ``exchange/data``;
    ``archive_has(name)``: whether the archive contains dataset ``name``.
    """
    if sigma_const is not None and abs_error_bound is not None:
        raise ValueError("give either sigma_const or abs_error_bound, not both")
    if (sigma_const is not None or abs_error_bound is not None) and sigma_file:
        raise ValueError("give either a sigma file or a scalar sigma, not both")
    if sigma_const is not None:
        if not sigma_const > 0:
            raise ValueError(f"sigma_const must be > 0, got {sigma_const}")
        return SigmaSource("const", const=float(sigma_const), model="sigma_const (argument)")
    if abs_error_bound is not None:
        if not abs_error_bound > 0:
            raise ValueError(f"abs_error_bound must be > 0, got {abs_error_bound}")
        return SigmaSource("const", const=float(abs_error_bound) / np.sqrt(3.0),
                           model=f"uniform, eb={abs_error_bound:g} (argument)")

    if sigma_file:
        path = str(sigma_file)
        if not Path(path).exists():
            raise FileNotFoundError(f"sigma file not found: {path}")
        kind = _kind_of(path)
        ds = ""
        if kind == "h5":
            ds = sigma_dataset or DEFAULT_DATASET
        elif kind == "npz":
            ds = _npz_key(path, sigma_dataset)
        src = SigmaSource(kind, path=path, dataset=ds, model=f"{kind} file")
        try:
            src.shape = _probe_shape(src)
        except KeyError as e:
            raise KeyError(f"sigma file {path!r} has no dataset {ds!r}") from e
        _check_shape(src.shape, data_shape, f"{path}" + (f":{ds}" if ds else ""))
        return src

    ds = sigma_dataset or DEFAULT_DATASET
    if archive_has(ds):
        src = SigmaSource("zarr", path=str(data_file), dataset=ds,
                          model=str(archive_attrs.get("uq_model", "array")))
        src.shape = _probe_shape(src)
        _check_shape(src.shape, data_shape, f"{data_file}:{ds}")
        return src
    if sigma_dataset:
        raise KeyError(f"archive {data_file} has no dataset {sigma_dataset!r}")
    if "sigma_const" in archive_attrs:
        return SigmaSource("const", const=float(archive_attrs["sigma_const"]),
                           model=str(archive_attrs.get("uq_model", "sigma_const attribute")))
    if "abs_error_bound" in archive_attrs:
        eb = float(archive_attrs["abs_error_bound"])
        return SigmaSource("const", const=eb / np.sqrt(3.0),
                           model=str(archive_attrs.get(
                               "uq_model", f"uniform, eb={eb:g} (attribute)")))
    return None


__all__ = ["DEFAULT_DATASET", "SigmaSource", "resolve_sigma_source"]
