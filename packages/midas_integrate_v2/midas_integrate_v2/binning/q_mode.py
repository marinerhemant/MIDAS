"""Guard for specs that ask for uniform Q bins.

``IntegrationSpec`` carries ``QMin`` / ``QMax`` / ``QBinSize``, and
``spec.n_r_bins`` then counts Q bins, but the native torch geometries bin in
radius.  Up to 0.9.1 they accepted such a spec and returned radius bins of the
Q-bin count: right shape, wrong axis, no error.
"""
from __future__ import annotations


def refuse_q_mode(spec, who: str) -> None:
    """Raise if *spec* asks for Q-uniform bins, which *who* does not implement."""
    if getattr(spec, "q_mode_active", False):
        raise NotImplementedError(
            f"{who}.from_spec bins in detector radius, but this spec asks for "
            "uniform Q bins (QMin/QMax/QBinSize). Use "
            "HardBinGeometry.from_spec_q(spec, q_min, q_step, n_q), or the v1 "
            "mapper (build_geometry), or clear QBinSize to bin in radius.")
