"""Official backend: the colleagues' simulator ``metasurface_sim`` (Task 1).

Two uses only, the GA and the local refinement keep the fast local judge:
  * validation of the final codes with the official metrics;
  * generation of the official reference codes that the local code cannot
    reproduce: Golay 2D Luke, MPS-MaxMF 2D, MPS-Alt 2D.

If the package is not installed, ``AVAILABLE`` is False and every function
returns None / an empty dict: the benchmark still runs with the local judge.
Install it with:  pip install -e <path>/livraison_tache2_ia
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

try:
    import metasurface_sim as ms
    AVAILABLE = True
except ImportError:  # package absent: documented, not fatal
    ms = None
    AVAILABLE = False

N_FFT_2D = 512  # same resolution as the local 2D judge and the partner scripts


N_FFT_1D = 1024  # meme valeur que simulateur_1d.N_FFT_OFFICIEL


def official_metrics_1d(bits, dx=0.5, theta_inc_deg=0.0, n_fft=N_FFT_1D):
    """Official 1D metrics (compute_metrics_1d) for one sequence, or None if unavailable."""
    if not AVAILABLE:
        return None
    b = np.asarray(bits, dtype=np.uint8).ravel()
    cfg = ms.MetasurfaceConfig(nx=b.size, ny=1, dx=dx, wavelength=1.0,
                               theta_inc_deg=theta_inc_deg, n_fft_x=n_fft)
    m = ms.compute_metrics_1d(b, cfg)
    return {"directivity_max_db": float(m["directivity_max_db"]),
            "peak_reduction_db": float(m["peak_reduction_db"]),
            "eta_vis": float(m["eta_vis"])}


def official_metrics_2d(bits: np.ndarray, dx: float = 0.5, dy: float = 0.5,
                        theta_inc_deg: float = 0.0, phi_inc_deg: float = 0.0
                        ) -> Optional[Dict[str, float]]:
    """Official Dmax / PeakRed / eta_vis of one (ny, nx) matrix, or None if unavailable."""
    if not AVAILABLE:
        return None
    B = np.asarray(bits, dtype=np.uint8)
    m = ms.evaluate_coding_matrix(B, dx=dx, dy=dy, wavelength=1.0,
                                  theta_inc_deg=theta_inc_deg, phi_inc_deg=phi_inc_deg,
                                  n_fft=N_FFT_2D)
    return {"directivity_max_db": float(m["directivity_max_db"]),
            "peak_reduction_db": float(m["peak_reduction_db"]),
            "eta_vis": float(m["eta_vis"])}


def official_references_1d(n: int) -> Dict[str, np.ndarray]:
    """Official 1D references: Rudin-Shapiro (all lengths) and MPS (verified lengths only, e.g. 50 and 64)."""
    if not AVAILABLE:
        return {}
    refs: Dict[str, np.ndarray] = {}
    # Rudin-Shapiro officiel : code de Golay exact aux puissances de 2, tronque sinon.
    rs = np.asarray(ms.generate_rudin_shapiro_1d(n), dtype=np.uint8).ravel()
    if rs.shape == (n,):
        refs["Reference Rudin-Shapiro 1D (officiel)"] = rs
    for variant, label in (("max_mf", "MPS-MaxMF"), ("alt", "MPS-Alt")):
        try:
            b = np.asarray(ms.get_mps_code_1d(n, variant), dtype=np.uint8).ravel()
        except ValueError:
            continue
        if b.shape == (n,):
            refs[f"Reference {label} 1D (officiel)"] = b
    return refs


def official_references_2d(n: int) -> Dict[str, np.ndarray]:
    """Official 2D reference codes available for an n x n surface.

    Golay 2D Luke exists for every n (exact at powers of two, truncated otherwise);
    the MPS codes only exist for the verified lengths (50 and 64 in 2D): the
    generator raises ValueError elsewhere, and the code is then simply skipped.
    """
    if not AVAILABLE:
        return {}
    refs: Dict[str, np.ndarray] = {}
    # Golay-RS separable officiel (produit exterieur de Rudin-Shapiro).
    try:
        refs["Reference Golay-RS separable 2D (officiel)"] = np.asarray(
            ms.generate_golay_rudin_shapiro_2d(n, n), dtype=np.uint8)
    except ValueError:
        pass
    try:
        refs["Reference Golay 2D Luke (officiel)"] = np.asarray(
            ms.generate_golay_nonseparable_2d(n, n), dtype=np.uint8)
    except ValueError:
        pass
    for variant, label in (("max_mf", "MPS-MaxMF"), ("alt", "MPS-Alt")):
        try:
            refs[f"Reference {label} 2D (officiel)"] = np.asarray(
                ms.generate_mps_2d(n, n, variant, variant), dtype=np.uint8)
        except ValueError:
            pass
    return {k: B for k, B in refs.items() if B.shape == (n, n)}
