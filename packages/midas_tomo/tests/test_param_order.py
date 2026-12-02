"""The meaning of a parameter file must not depend on the order of its lines."""
import numpy as np
import pytest

from midas_tomo import backend_c, run_tomo_from_sinos


@pytest.mark.parametrize("moved", ["areSinos", "AutoCentering"])
def test_moving_a_flag_to_the_end_changes_nothing(tmp_path, moved):
    if not backend_c.available():
        pytest.skip(backend_c.why_unavailable())
    sino = np.zeros((2, 30, 32), np.float32)
    sino[:, :, 9:14] = 1.0
    # unequal projection totals: with equal ones the ring correction stops
    # before doing anything, and its flag could be lost unnoticed
    sino *= np.linspace(0.8, 1.2, 30, dtype=np.float32)[None, :, None]
    om = np.arange(0.0, 180.0, 6.0)
    run_tomo_from_sinos(sino, tmp_path, om, shifts=4.0, do_log=False, n_cpus=1,
                        ring_removal=1.0, do_cleanup=False, backend="subprocess")
    par = tmp_path / "midastomo.par"
    outputs = sorted(p for p in tmp_path.glob("output*") if p.is_file())
    assert outputs
    first = [p.read_bytes() for p in outputs]
    plain = run_tomo_from_sinos(sino, tmp_path / "noring", om, shifts=4.0, do_log=False,
                                n_cpus=1, backend="subprocess")
    ringed = np.frombuffer(first[0], np.float32)
    assert ringed.size == plain.size and np.abs(ringed - plain.ravel()).max() > 1e-3
    lines = par.read_text().splitlines()
    line = [l for l in lines if l.split()[0] == moved]
    assert len(line) == 1 and any(l.startswith("ringRemovalCoeff") for l in lines)
    par.write_text("\n".join([l for l in lines if l not in line] + line) + "\n")
    backend_c.run_binary(par, 1, cwd=tmp_path)
    for p, before in zip(outputs, first):
        np.testing.assert_allclose(np.frombuffer(p.read_bytes(), np.float32),
                                   np.frombuffer(before, np.float32), rtol=0, atol=1e-6)
