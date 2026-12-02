"""A diffraction-tomography scan stored as area-detector HDF5 files.

:class:`~midas_dt.scan.DTScan` reads headered raw binaries.  This reads the
HDF5 files an EPICS area detector writes, which is what APS 1-ID Varex data
are: ``exchange/data`` (frames), ``exchange/data_dark``, and per-frame
metadata arrays that hold one entry for EVERY saved frame, dark included, with
``misc/DetSaveDest`` naming where each went.

Layouts
-------
A translation is either **one file holding a stack** of frames (one per
rotation step), or **a list of files holding one frame each**.

Nothing about the instrument is assumed
---------------------------------------
* the rotation angles are given (start and step, or a dataset), and **whether to
  negate them must be stated**: the sense of the stage differs between stages at
  the same beamline, and a wrong sign gives a mirrored reconstruction with no
  error anywhere;
* **no frame is skipped** unless ``skip_frames`` says so;
* **no monitor is applied** unless ``monitor_path`` names one.  It must be a
  counter UPSTREAM of the sample: one behind the sample also measures its
  absorption, and dividing by it distorts the sinograms.
"""

from __future__ import annotations

import logging
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

__all__ = ["H5Scan", "read_monitor"]

log = logging.getLogger(__name__)

_DEST_PATH = "misc/DetSaveDest"


def _h5():
    try:
        import h5py
    except ImportError as exc:                       # pragma: no cover
        raise ImportError("reading HDF5 scans needs h5py: pip install h5py") from exc
    try:
        import hdf5plugin  # noqa: F401  (registers compression filters)
    except ImportError:                              # pragma: no cover
        pass
    return h5py


def _text(v) -> str:
    return (v.decode(errors="replace") if isinstance(v, bytes) else str(v)).strip("/ \x00")


def _stack_shape(fh, path: Path, data_path: str) -> tuple[int, int, int]:
    if data_path not in fh:
        raise KeyError(f"{path} has no dataset {data_path!r}")
    d = fh[data_path]
    if d.ndim == 2:
        return (1, *d.shape)
    if d.ndim == 3:
        return tuple(d.shape)
    raise ValueError(f"{path}:{data_path} must be 2-D or 3-D, got shape {d.shape}")


def _mean_frames(fh, dataset: str, start: int = 0) -> np.ndarray:
    d = fh[dataset]
    if d.ndim == 2:
        return np.asarray(d, dtype=np.float64)
    if d.shape[0] <= start:
        raise ValueError(f"{dataset} has {d.shape[0]} frames; cannot skip {start}")
    acc = np.zeros(d.shape[1:], dtype=np.float64)
    for k in range(start, d.shape[0]):
        acc += d[k]
    return acc / (d.shape[0] - start)


def read_monitor(path: str | Path, monitor_path: str, *,
                 data_path: str = "exchange/data",
                 dark_path: str | None = "exchange/data_dark",
                 monitor_dark: float | None = None,
                 save_dest_path: str = _DEST_PATH) -> np.ndarray:
    """Net monitor counts of one file, one value per data frame.

    The counter's dark offset is ``monitor_dark`` if given, else the median of
    its entries for the dark frames.  The entries are matched to frames by
    their number: one per data frame, or one per saved frame with
    ``misc/DetSaveDest`` saying which is which.  Anything else raises, because
    guessing the order would silently mis-normalise projections.
    """
    h5py = _h5()
    path = Path(path)
    with h5py.File(path, "r") as fh:
        n_data = _stack_shape(fh, path, data_path)[0]
        if monitor_path not in fh:
            raise KeyError(f"{path} has no dataset {monitor_path!r}")
        m = np.asarray(fh[monitor_path], dtype=np.float64).ravel()
        dest = ([_text(v) for v in np.asarray(fh[save_dest_path]).ravel()]
                if save_dest_path in fh else [])

    dark_entries = np.empty(0)
    if len(dest) == m.size:
        is_data = np.array([d == data_path.strip("/") for d in dest])
        if int(is_data.sum()) != n_data:
            raise ValueError(
                f"{path}: {save_dest_path} names {int(is_data.sum())} entries "
                f"for {data_path!r} but it holds {n_data} frames")
        values = m[is_data]
        if dark_path:
            dark_entries = m[np.array([d == dark_path.strip("/") for d in dest])]
    elif m.size == n_data:
        values = m
    else:
        raise ValueError(
            f"{path}: {monitor_path} has {m.size} entries for {n_data} data "
            f"frames and {save_dest_path} does not identify them")

    if monitor_dark is None:
        if dark_entries.size:
            monitor_dark = float(np.median(dark_entries))
        else:
            warnings.warn(
                f"{path.name}: no dark entries for {monitor_path}; its offset is "
                "taken as zero. Pass monitor_dark if the counter has one.",
                UserWarning, stacklevel=2)
            monitor_dark = 0.0
    return values - monitor_dark


@dataclass
class H5Scan:
    """One XRD-CT acquisition stored as HDF5.  Build with :meth:`from_files`.

    Attributes
    ----------
    translations : list
        Per translation, in translation order: a ``Path`` to a stack, or a list
        of ``Path`` with one frame each.
    omega_deg : ndarray
        Angle of every USED frame, in the sample sense (negation applied).
    """

    translations: list
    omega_deg: np.ndarray
    data_path: str = "exchange/data"
    dark_path: str | None = "exchange/data_dark"
    dark_file: Path | None = None
    monitor_path: str | None = None
    monitor_dark: float | None = None
    skip_frames: int = 0
    save_dest_path: str = _DEST_PATH
    _frame_shape: tuple = field(default=(), repr=False)

    # ---------------------------------------------------------------- build
    @classmethod
    def from_files(
        cls,
        translations: Sequence,
        *,
        negate_omega: bool,
        omega_start: float | None = None,
        omega_step: float | None = None,
        omega_path: str | None = None,
        data_path: str = "exchange/data",
        dark_path: str | None = "exchange/data_dark",
        dark_file: str | Path | None = None,
        monitor_path: str | None = None,
        monitor_dark: float | None = None,
        skip_frames: int = 0,
        save_dest_path: str = _DEST_PATH,
    ) -> "H5Scan":
        """Check the files and lay out the angles.

        Parameters
        ----------
        translations : sequence
            One entry per translation: a file, or a list of single-frame files.
        negate_omega : bool
            Required.  True if the stage turns opposite to the MIDAS sense (the
            1-ID aero stage does; the load-frame stage there does not).
        omega_start, omega_step : float
            Logged angle of the FIRST FRAME IN THE FILE (before skipping) and
            the step per frame.  Or give ``omega_path``, a dataset holding one
            logged angle per frame, read from the first translation.
        dark_path, dark_file :
            The dark comes from ``dark_path`` in ``dark_file`` if that is
            given, else from ``dark_path`` in each translation's own (first)
            file.  ``dark_path=None``: no dark.
        """
        items: list = []
        for entry in translations:
            if isinstance(entry, (str, Path)):
                items.append(Path(entry))
            else:
                files = [Path(f) for f in entry]
                if not files:
                    raise ValueError("a translation with no files")
                items.append(files)
        if not items:
            raise ValueError("a scan needs at least one translation")
        every = [f for it in items for f in (it if isinstance(it, list) else [it])]
        missing = [f for f in every if not f.is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} file(s) missing, first: {missing[0]}")
        if len(set(map(str, every))) != len(every):
            raise ValueError("the same file appears more than once in the scan")
        if skip_frames < 0:
            raise ValueError("skip_frames must be >= 0")

        h5py = _h5()
        counts, shapes = [], set()
        for it in items:
            if isinstance(it, list):
                for f in it:
                    with h5py.File(f, "r") as fh:
                        n, nz, ny = _stack_shape(fh, f, data_path)
                    if n != 1:
                        raise ValueError(
                            f"{f} holds {n} frames; in a list-of-files "
                            "translation each file must hold exactly one")
                    shapes.add((nz, ny))
                counts.append(len(it))
            else:
                with h5py.File(it, "r") as fh:
                    n, nz, ny = _stack_shape(fh, it, data_path)
                counts.append(n)
                shapes.add((nz, ny))
        if len(shapes) != 1:
            raise ValueError(f"frames differ in shape across files: {sorted(shapes)}")
        if len(set(counts)) != 1:
            bad = {i: c for i, c in enumerate(counts) if c != counts[0]}
            raise ValueError(
                f"translations hold different frame counts: translation 0 has "
                f"{counts[0]}, others {bad}")
        n_used = counts[0] - skip_frames
        if n_used < 1:
            raise ValueError(f"{counts[0]} frames per translation, skipping {skip_frames}")

        if omega_path is not None:
            if omega_start is not None or omega_step is not None:
                raise ValueError("give omega_path OR omega_start/omega_step")
            first = items[0]
            if isinstance(first, list):
                logged = []
                for f in first:
                    with h5py.File(f, "r") as fh:
                        logged.append(float(np.asarray(fh[omega_path]).ravel()[0]))
                logged = np.asarray(logged)
            else:
                with h5py.File(first, "r") as fh:
                    logged = np.asarray(fh[omega_path], dtype=np.float64).ravel()
            if logged.size != counts[0]:
                raise ValueError(
                    f"{omega_path} has {logged.size} angles for {counts[0]} frames")
        else:
            if omega_start is None or omega_step is None:
                raise ValueError("give omega_start and omega_step, or omega_path")
            logged = omega_start + omega_step * np.arange(counts[0], dtype=np.float64)
        omega = np.asarray(logged[skip_frames:], dtype=np.float64)
        if negate_omega:
            omega = -omega

        return cls(translations=items, omega_deg=omega, data_path=data_path,
                   dark_path=dark_path,
                   dark_file=None if dark_file is None else Path(dark_file),
                   monitor_path=monitor_path, monitor_dark=monitor_dark,
                   skip_frames=skip_frames, save_dest_path=save_dest_path,
                   _frame_shape=next(iter(shapes)))

    # ----------------------------------------------------------------- shape
    @property
    def n_translations(self) -> int:
        return len(self.translations)

    @property
    def n_frames(self) -> int:
        return int(self.omega_deg.size)

    @property
    def frame_shape(self) -> tuple[int, int]:
        """``(rows, cols)`` of a frame as stored (no image transform applied)."""
        return self._frame_shape

    def _check(self, translation: int, frame: int = 0) -> None:
        if not 0 <= translation < self.n_translations:
            raise IndexError(f"translation {translation} out of range "
                             f"(0..{self.n_translations - 1})")
        if not 0 <= frame < self.n_frames:
            raise IndexError(f"frame {frame} out of range (0..{self.n_frames - 1})")

    # ------------------------------------------------------------------ read
    @contextmanager
    def reader(self, translation: int):
        """``with scan.reader(t) as read: img = read(frame)``, opening once."""
        self._check(translation)
        h5py = _h5()
        item = self.translations[translation]
        if isinstance(item, list):
            def read(frame: int) -> np.ndarray:
                self._check(translation, frame)
                with h5py.File(item[frame + self.skip_frames], "r") as fh:
                    d = fh[self.data_path]
                    return np.asarray(d if d.ndim == 2 else d[0])
            yield read
        else:
            with h5py.File(item, "r") as fh:
                d = fh[self.data_path]

                def read(frame: int) -> np.ndarray:
                    self._check(translation, frame)
                    return np.asarray(d if d.ndim == 2 else d[frame + self.skip_frames])
                yield read

    def frame(self, translation: int, frame: int) -> np.ndarray:
        """One frame as stored."""
        with self.reader(translation) as read:
            return read(frame)

    def iter_frames(self, translation: int) -> Iterator[np.ndarray]:
        with self.reader(translation) as read:
            for f in range(self.n_frames):
                yield read(f)

    def dark(self, translation: int = 0) -> np.ndarray | None:
        """The dark frame (mean of the dark stack) for *translation*.

        From ``dark_file`` if set, else from the translation's own file; ``None``
        when ``dark_path`` is ``None``.
        """
        if self.dark_path is None:
            return None
        self._check(translation)
        h5py = _h5()
        source = self.dark_file
        if source is None:
            item = self.translations[translation]
            source = item[0] if isinstance(item, list) else item
        with h5py.File(source, "r") as fh:
            if self.dark_path not in fh:
                raise KeyError(f"{source} has no dataset {self.dark_path!r}; give "
                               "dark_file, or dark_path=None for no dark")
            return _mean_frames(fh, self.dark_path)

    def monitor(self, translation: int) -> np.ndarray | None:
        """Net monitor counts, one per used frame, or ``None`` if not configured.

        Raises if any is not positive: a frame with no beam cannot be
        normalised.
        """
        if self.monitor_path is None:
            return None
        self._check(translation)
        item = self.translations[translation]
        files = item if isinstance(item, list) else [item]
        values = np.concatenate([
            read_monitor(f, self.monitor_path, data_path=self.data_path,
                         dark_path=self.dark_path, monitor_dark=self.monitor_dark,
                         save_dest_path=self.save_dest_path)
            for f in files])
        values = values[self.skip_frames:]
        if values.size != self.n_frames:
            raise ValueError(f"translation {translation}: {values.size} monitor "
                             f"values for {self.n_frames} frames")
        if not np.all(values > 0):
            bad = np.flatnonzero(~(values > 0))
            raise ValueError(
                f"translation {translation}: monitor not positive in {bad.size} "
                f"frame(s) (first: frame {int(bad[0])}, value {values[bad[0]]:g}). "
                "No beam in those frames, or a wrong monitor channel.")
        return values

    def describe(self) -> str:
        kind = "stacks" if not isinstance(self.translations[0], list) else "single-frame files"
        return (f"{self.n_translations} translations x {self.n_frames} frames "
                f"({self.frame_shape[0]}x{self.frame_shape[1]}, {kind}), omega "
                f"{self.omega_deg[0]:g}..{self.omega_deg[-1]:g} deg, "
                f"skip_frames={self.skip_frames}, monitor={self.monitor_path}")
