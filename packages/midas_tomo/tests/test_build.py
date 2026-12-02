"""The installed engine must start and say which version it is."""
import re
import subprocess

import pytest

from midas_tomo import backend_c

needs_binary = pytest.mark.skipif(not backend_c.available(),
                                  reason=backend_c.why_unavailable())


@needs_binary
def test_the_installed_binary_starts_and_names_its_version():
    """It could be present but unable to load HDF5, and its banner read
    "midas-tomo v{project.version}"."""
    p = subprocess.run([str(backend_c.binary_path())], capture_output=True, text=True)
    out = p.stdout + p.stderr
    assert "Usage" in out, out[-600:]
    assert re.search(r"midas-tomo v\d+\.\d+\.\d+", out), out[:200]


def test_a_binary_that_cannot_start_is_reported_as_such(tmp_path, monkeypatch):
    fake = tmp_path / backend_c.CPU_BINARY
    fake.write_text("#!/bin/sh\necho 'Library not loaded: libhdf5' >&2\nexit 134\n")
    fake.chmod(0o755)
    monkeypatch.setattr(backend_c, "_candidates", lambda name: [tmp_path / name])
    par = tmp_path / "x.par"
    par.write_text("\n")
    for kw in (dict(), dict(deterministic=True), dict(check=False)):
        with pytest.raises(backend_c.TomoBackendUnavailableError,
                           match="does not start.*Library not loaded"):
            backend_c.run_binary(par, 1, capture_output=True, **kw)


@needs_binary
def test_a_working_binary_still_returns_its_failures_when_asked_not_to_raise(tmp_path):
    par = tmp_path / "x.par"
    par.write_text("\n")                                   # missing every key
    proc = backend_c.run_binary(par, 1, cwd=tmp_path, check=False, capture_output=True)
    assert proc.returncode != 0
    with pytest.raises(subprocess.CalledProcessError):
        backend_c.run_binary(par, 1, cwd=tmp_path, capture_output=True)
