"""Local bit-flip refinement on the exact judge (port of the partner's routines).

Ports, adapted to the re-implemented exact judge:
  * 1D: ``simulateur_1d.recherche_local`` with ``NB_CANDIDATS = NX`` — every
    iteration tries all single-bit flips, keeps the best improving one; the
    spectrum is updated incrementally (AF' = AF + (-2 I_n) * basis_n) instead of
    being recomputed;
  * 2D: ``affinage_2d.Critere2D.affiner`` — separable delta
    ey[m](v) * ex[n](u) restricted to the visible-disc grid points, evaluated
    for a batch of randomly drawn candidate cells at each iteration.

The refinement criterion is the GA fitness itself: Dmax penalized below the
eta_vis threshold, so the refinement cannot push energy outside the visible
domain to lower the peak. Each iteration evaluates ``nb_candidates`` spectra,
counted as physics evaluations (upper bound, like the partner's "<=" counts).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from physics.exact_judge import (
    ExactJudge1D,
    ExactJudge2D,
    bits_to_currents,
    penalized_dmax,
)


def refine_1d(bits: np.ndarray, judge: ExactJudge1D, iterations: int = 60,
              rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, Dict[str, float], int]:
    """Greedy single-bit-flip descent on the penalized 1D exact-judge score."""
    rng = rng or np.random.default_rng(0)
    I = bits_to_currents(bits).astype(np.float64).copy()
    af = judge.af_from_currents(I)

    vis = judge.visible
    w = judge.trap_weights
    du = judge.du
    basis = judge.basis

    def score_of(af_vec: np.ndarray) -> Tuple[float, float]:
        P = np.abs(af_vec) ** 2
        Pv = P[vis]
        peak = float(Pv.max())
        mean_lin = float((P * w).sum() * du / 2.0)
        dmax = 10.0 * np.log10(max(peak, 1e-300) / max(mean_lin, 1e-300))
        eta = float(Pv.sum()) / judge.total_power
        score = float(penalized_dmax(np.array([dmax]), np.array([eta]), judge.seuil_eta)[0])
        return score, dmax

    cur_score, cur_dmax = score_of(af)
    flips = 0
    for _ in range(iterations):
        # Candidate spectra for flipping every bit: AF + (-2 I_n) * basis_n.
        deltas = (-2.0 * I)[:, None] * basis                    # (N, n_fft)
        cand = af[None, :] + deltas                             # (N, n_fft)
        P = np.abs(cand) ** 2
        Pv = P[:, vis]
        peaks = Pv.max(axis=-1)
        means = (P * w).sum(axis=-1) * du / 2.0
        dmaxs = 10.0 * np.log10(np.maximum(peaks, 1e-300) / np.maximum(means, 1e-300))
        etas = Pv.sum(axis=-1) / judge.total_power
        scores = penalized_dmax(dmaxs, etas, judge.seuil_eta)
        j = int(np.argmin(scores))
        if scores[j] < cur_score - 1e-12:
            af = cand[j]
            I[j] *= -1.0
            cur_score = float(scores[j])
            cur_dmax = float(dmaxs[j])
            flips += 1
        else:
            break
    new_bits = ((1.0 - I) / 2.0).astype(np.uint8)
    m = judge.evaluate(new_bits[None, :])
    evals = iterations * judge.n  # upper bound, all-bit sweep per iteration
    return new_bits, m.row(0) | {"bits_inverses": flips}, evals


def refine_2d(bits: np.ndarray, judge: ExactJudge2D, iterations: int = 120,
              nb_candidates: int = 32,
              rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, Dict[str, float], int]:
    """Greedy bit-flip descent on the penalized 2D exact-judge score (separable deltas)."""
    rng = rng or np.random.default_rng(0)
    B = np.asarray(bits, dtype=np.uint8)
    ny, nx = B.shape
    if (nx, ny) != (judge.nx, judge.ny):
        raise ValueError("matrix shape does not match the judge")
    I = bits_to_currents(B).astype(np.float64)
    af = judge.af_kept(I)
    ex, ey = judge.ex, judge.ey
    iv, iu = judge.iv, judge.iu
    w_kept = judge.w_kept

    def score_of(af_vec: np.ndarray) -> Tuple[float, float]:
        P = np.abs(af_vec) ** 2
        peak = float(P.max())
        mean_lin = float(P @ w_kept)
        dmax = 10.0 * np.log10(max(peak, 1e-300) / max(mean_lin, 1e-300))
        eta = float(P.sum()) / judge.total_power
        score = float(penalized_dmax(np.array([dmax]), np.array([eta]), judge.seuil_eta)[0])
        return score, dmax

    cur_score, _ = score_of(af)
    flips = 0
    for _ in range(iterations):
        k = rng.choice(ny * nx, size=min(nb_candidates, ny * nx), replace=False)
        mm, nn = k // nx, k % nx
        s = (-2.0 * I[mm, nn]).astype(np.complex64)[:, None]
        # Separable delta on the kept grid: s * ey[m](v_iv) * ex[n](u_iu).
        cand = af[None, :] + s * (ey[mm][:, iv] * ex[nn][:, iu])
        scores = judge.score_from_kept_af(cand)
        j = int(np.argmin(scores))
        if scores[j] < cur_score - 1e-12:
            af = cand[j]
            I[mm[j], nn[j]] *= -1.0
            cur_score = float(scores[j])
            flips += 1
        # Pas d'arret anticipe : seuls nb_candidates bits sont testes par iteration,
        # un tirage sans amelioration ne signifie pas qu'on est a un optimum local
        # (comme dans affinage_2d.Critere2D.affiner, qui continue jusqu'au bout).
    new_bits = ((1.0 - I) / 2.0).astype(np.uint8)
    m = judge.evaluate(new_bits[None, :, :])
    evals = iterations * nb_candidates  # upper bound
    return new_bits, m.row(0) | {"bits_inverses": flips}, evals
