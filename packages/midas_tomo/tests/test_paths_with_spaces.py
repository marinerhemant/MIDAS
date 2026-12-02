"""A space in the working directory must not truncate the engine's file names."""
import numpy as np
import pytest

from midas_tomo import backend_c, backend_lib, run_tomo_from_sinos
from midas_tomo.config import TomoConfig


def _sinos():
    s = np.zeros((2, 30, 32), np.float32)
    s[:, :, 14:18] = 1.0
    return s, np.arange(0.0, 180.0, 6.0)


@pytest.mark.parametrize("backend", ["library", "subprocess"])
@pytest.mark.parametrize("folder", ["with space", "run #2", "two  spaces"])
def test_reconstruction_from_a_folder_with_spaces(tmp_path, backend, folder):
    if backend == "library" and not backend_lib.available():
        pytest.skip(backend_lib.why_unavailable())
    if backend == "subprocess" and not backend_c.available():
        pytest.skip(backend_c.why_unavailable())
    sino, om = _sinos()
    kw = dict(shifts=0.0, do_log=False, n_cpus=1, backend=backend)
    ref = run_tomo_from_sinos(sino, tmp_path / "plain", om, **kw)
    got = run_tomo_from_sinos(sino, tmp_path / folder, om, **kw)
    assert np.abs(ref).max() > 0
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-5 * np.abs(ref).max())


def test_param_file_round_trip_keeps_spaces(tmp_path):
    d = tmp_path / "my data #3"
    d.mkdir()
    p = tmp_path / "t.par"
    p.write_text(f"dataFileName {d}/in file.bin # the sinograms\n"
                 f"reconFileName {d}/out stem\n"
                 f"thetaFileName {d}/theta list.txt\n"
                 "detXdim 32\ndetYdim 2\n")
    cfg = TomoConfig.from_param_file(p)
    assert str(cfg.data_file) == f"{d}/in file.bin"
    assert str(cfg.recon_file) == f"{d}/out stem"
    assert str(cfg.theta_file) == f"{d}/theta list.txt"
