"""A raw-data folder with a space in its name must not be cut at the space."""
import sys

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")

from midas_zipper import ff_zip


def _ge(path, frames, value):
    with open(path, "wb") as f:
        f.write(b"\0" * 8192)
        np.full((frames, 32, 32), value, np.uint16).tofile(f)


def _params(tmp_path, raw):
    p = tmp_path / "P.txt"
    p.write_text(f"RawFolder {raw} ;\nDark {raw}/my dark_000009.ge3\nFileStem img\n"
                 "Padding 6\nExt .ge3\nStartFileNrFirstLayer 1\nNrFilesPerSweep 1\n"
                 "NrPixels 32\nOmegaStart 0\nOmegaStep 90\nHeadSize 8192\n"
                 "RingThresh 1 80\n")
    return p


def test_path_values_are_whole_and_other_values_unchanged(tmp_path):
    raw = tmp_path / "my raw  data"
    cfg = ff_zip.parse_parameter_file(_params(tmp_path, raw))
    assert cfg["RawFolder"] == str(raw)
    assert cfg["Dark"] == f"{raw}/my dark_000009.ge3"
    assert cfg["RingThresh"] == [1, 80] and cfg["NrPixels"] == 32 and cfg["OmegaStep"] == 90


def test_zip_from_a_raw_folder_with_a_space(tmp_path, monkeypatch):
    raw = tmp_path / "my raw data"
    raw.mkdir()
    _ge(raw / "img_000001.ge3", 4, 500)
    _ge(raw / "my dark_000009.ge3", 2, 100)
    out = tmp_path / "result folder"
    out.mkdir()
    monkeypatch.setattr(sys, "argv", ["ff_zip", "-resultFolder", str(out),
                                      "-paramFN", str(_params(tmp_path, raw))])
    ff_zip.main()
    zips = list(out.rglob("*.zip"))
    assert len(zips) == 1, list(out.rglob("*"))
    with zarr.ZipStore(str(zips[0]), mode="r") as store:
        z = zarr.open_group(store=store, mode="r")
        assert z["exchange/data"].shape == (4, 32, 32)
        # both files were found: the dark from the same folder has been subtracted
        assert int(np.asarray(z["exchange/data"][0]).max()) == 400


def test_mask_and_free_standing_semicolon(tmp_path):
    p = tmp_path / "P.txt"
    p.write_text("MaskFN /d/my mask.tif ;\nRawFolder /d/raw run ; beamtime A\n"
                 "DarkFN /d/a;b/dark.ge3;\n")
    cfg = ff_zip.parse_parameter_file(p)
    assert cfg["MaskFN"] == "/d/my mask.tif"
    assert cfg["RawFolder"] == "/d/raw run"
    assert cfg["DarkFN"] == "/d/a;b/dark.ge3"          # a ';' inside a name stays


@pytest.mark.parametrize("stored", [
    np.array(["/d/x", ";"]),                            # words, as older archives hold it
    np.array([np.bytes_(b"/d/x;")]),                    # ';' attached
])
def test_refresh_of_an_older_archive_value(tmp_path, stored):
    """Build-time keys: the same path, no rebuild demanded. Other keys: the
    consumer reads the stored string literally, so it is rewritten."""
    from midas_zipper import param_refresh as pr

    z = tmp_path / "a.zarr"
    root = zarr.open_group(str(z), mode="w")
    group = root.require_group(pr.ANALYSIS_PATH)
    for key in ("RawFolder", "ResultFolder"):
        group.create_dataset(key, data=stored)
    par = tmp_path / "P.txt"
    par.write_text("RawFolder /d/x ;\nResultFolder /d/x\n")
    refreshable, baked_in, _ = pr.diff_analysis_params(z, par)
    assert [c.source_key for c in refreshable] == ["ResultFolder"] and baked_in == []
    assert "/d/x" in refreshable[0].describe()          # formatting used to raise
    par.write_text("RawFolder /d/other\nResultFolder /d/x\n")
    assert [c.source_key for c in pr.diff_analysis_params(z, par)[1]] == ["RawFolder"]


@pytest.mark.parametrize("line", ["SampleNote ti64 heat two", "NumDarkFrames 5 ;"])
def test_refresh_of_a_freshly_built_archive_with_a_multi_word_value(tmp_path, monkeypatch, line):
    """Values that are several words are stored as word lists by this zipper too:
    an unedited file must refresh to nothing, repeatedly."""
    from midas_zipper import param_refresh as pr

    raw = tmp_path / "raw"
    raw.mkdir()
    _ge(raw / "img_000001.ge3", 4, 500)
    _ge(raw / "my dark_000009.ge3", 2, 100)
    par = _params(tmp_path, raw)
    par.write_text(par.read_text() + line + "\n")
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(sys, "argv", ["ff_zip", "-resultFolder", str(out), "-paramFN", str(par)])
    ff_zip.main()
    z = next(out.rglob("*.zip"))
    for _ in range(2):
        refreshable, baked_in, _w = pr.diff_analysis_params(z, par)
        assert [c.source_key for c in refreshable] == [] and baked_in == []
        pr.refresh_analysis_params(z, par)
