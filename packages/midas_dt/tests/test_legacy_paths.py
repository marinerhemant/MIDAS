"""Folder names with spaces in a legacy parameter file."""
from midas_dt.geometry import parse_legacy_params


def test_folder_values_keep_their_spaces(tmp_path):
    p = tmp_path / "P.txt"
    p.write_text("RawFolder /data/my raw  data ;\nSeedFolder /data/seed dir  # c\n"
                 "FileStem sam\nPadding 6\n")
    out = parse_legacy_params(p)
    assert out["RawFolder"] == "/data/my raw  data"
    assert out["SeedFolder"] == "/data/seed dir"
    assert out["FileStem"] == "sam"


def test_dark_and_output_names_keep_their_spaces(tmp_path):
    p = tmp_path / "P.txt"
    p.write_text("Dark /d/my dark.ge3 ; note\ndarkFN /d/d k.h5;\nOutFolder /d/out dir\n")
    out = parse_legacy_params(p)
    assert (out["Dark"], out["darkFN"], out["OutFolder"]) == (
        "/d/my dark.ge3", "/d/d k.h5", "/d/out dir")
