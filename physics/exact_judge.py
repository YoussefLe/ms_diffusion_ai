"""Exact physical judge replicating the partner's official metrics (Dmax, eta_vis, PeakRed).

The partner project relies on the colleagues' package ``metasurface_sim``, which is
not available on this machine. This module therefore re-implements, bit for bit in
spirit, the formulas documented in the partner's own scripts (read-only folder
``tache 2 reseau separable``):

* ``simulateur_1d.py`` (1D): AF(u) = sum_n I_n exp(j 2 pi (dx/lambda) n u),
  I = 1 - 2B (bit 1 = phase 180 deg), power normalized by N^2; Dmax 1D =
  10 log10(peak_visible / trapezoidal mean over u), n_fft = 1024.
* ``affinage_2d.py`` / ``verifier_matrice.py`` (2D): spectrum computed on the FFT
  box |u| <= 1/(2 dx~), |v| <= 1/(2 dy~) with n_fft = 512; Dmax 2D =
  10 log10(peak over the visible disc / solid-angle weighted mean over the
  hemisphere, quadrature 181 x 360 scattered bilinearly onto the FFT grid);
  PeakRed = -10 log10(P_peak / (Ncells^2)) reported as a positive magnitude;
  eta_vis = energy inside the visible disc / total energy of the FFT box;
  incidence handled with the ramp exp(-j 2 pi (dx~ n u_s + dy~ m v_s)).

The judge is validated against the metrics recorded in the partner's JSON files
(see tests/test_nn1_integration.py): Rudin-Shapiro 1D Dmax values from
``resume_tailles.json``, and the 2D metrics of ``matrice_2d_separable.npy`` /
``affinage_2d_meilleure.npy`` from ``separable_2d_resultat.json`` /
``affinage_2d_resultat.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from config import Config

# Partner defaults (documented in simulateur_1d.py / separable_2d.py / affinage_2d.py).
N_FFT_1D = 1024       # official 1D spectrum resolution
N_FFT_2D = 512        # official 2D spectrum resolution
N_THETA_QUAD = 181    # hemisphere quadrature (same defaults as evaluate_coding_matrix)
N_PHI_QUAD = 360
ETA_VIS_SEUIL = 0.60  # checkerboard trap: a code is only valid if eta_vis >= seuil
ETA_PENALTY_DB = 100.0  # dB added per unit of eta_vis deficit


def bits_to_currents(bits: np.ndarray) -> np.ndarray:
    """Bits {0,1} -> currents +/-1 (bit 1 = phase 180 deg, I = 1 - 2B)."""
    return 1.0 - 2.0 * np.asarray(bits, dtype=np.float64)


def seuil_eta_effectif(dx: float, dy: float, seuil: float = ETA_VIS_SEUIL) -> float:
    """Pitch-adapted eta_vis threshold (port of affinage_2d.seuil_eta_effectif).

    The FFT box extends up to |u| = 1/(2 dx~); when dx < lambda/2 the box exceeds
    the visible disc and eta_vis drops for every code, so the threshold is scaled
    accordingly (a uniform diffuse pattern keeps the reference value).
    """
    ux = max(1.0, 1.0 / (2.0 * dx))
    uy = max(1.0, 1.0 / (2.0 * dy))
    return seuil / (ux * uy)


def penalized_dmax(dmax_db: np.ndarray, eta_vis: np.ndarray, seuil: float) -> np.ndarray:
    """GA fitness (lower is better): Dmax plus a strong penalty under the eta_vis threshold."""
    deficit = np.maximum(0.0, seuil - np.asarray(eta_vis))
    return np.asarray(dmax_db) + ETA_PENALTY_DB * deficit


@dataclass
class ExactMetrics:
    """Batch of official-style metrics."""

    dmax_db: np.ndarray
    peak_reduction_db: np.ndarray
    eta_vis: np.ndarray
    peak_lin: np.ndarray

    def __getitem__(self, k: str) -> np.ndarray:
        return getattr(self, k)

    def row(self, i: int = 0) -> Dict[str, float]:
        return {
            "directivity_max_db": float(self.dmax_db[i]),
            "peak_reduction_db": float(self.peak_reduction_db[i]),
            "eta_vis": float(self.eta_vis[i]),
        }


class ExactJudge1D:
    """Official-style 1D judge on the FFT grid (u = sin(theta), normal-incidence default)."""

    def __init__(
        self,
        n: int,
        dx_tilde: float = 0.5,
        theta_inc_deg: float = 0.0,
        n_fft: int = N_FFT_1D,
    ) -> None:
        if n_fft % 2:
            raise ValueError("n_fft must be even")
        self.n = int(n)
        self.dx_tilde = float(dx_tilde)
        self.n_fft = int(n_fft)
        # u_k = k / (n_fft * dx_tilde), box |u| <= 1/(2 dx_tilde) (fftshift -> ascending order).
        self.u = np.fft.fftshift(np.fft.fftfreq(self.n_fft, d=self.dx_tilde))
        self.du = float(self.u[1] - self.u[0])
        self.visible = np.abs(self.u) <= 1.0 + 1e-9
        # Trapezoidal mean over the visible interval (u = +/-1 boundary points count half).
        edge = np.abs(np.abs(self.u) - 1.0) <= self.du / 2.0
        self.trap_weights = np.where(edge, 0.5, 1.0) * self.visible
        # Incidence ramp exp(-j 2 pi dx~ n u_s), u_s = sin(theta_inc).
        us = float(np.sin(np.radians(theta_inc_deg)))
        idx = np.arange(self.n, dtype=np.float64)
        # Signe + : apres le conj() de af_from_currents, on obtient bien exp(j 2 pi dx~ n (u - u_s)),
        # coherent avec la base utilisee par l'affinage (sinon le diagramme est evalue en u + u_s).
        self.ramp = np.exp(+1j * 2.0 * np.pi * self.dx_tilde * idx * us).astype(np.complex128)
        # Cell basis on the (shifted) FFT grid for the target field
        # AF(u) = sum_n I_n exp(j 2 pi dx~ n (u - u_s)); flipping bit n changes
        # AF by (-2 I_n) * basis[n] (spectrum already normalized by N, hence the
        # 1/N factor here). Used by the incremental bit-flip refinement.
        self.basis = np.exp(
            1j * 2.0 * np.pi * self.dx_tilde * idx[:, None] * (self.u[None, :] - us)
        ).astype(np.complex128) / self.n
        self.norm2 = float(self.n) ** 2
        # Total spectrum energy is code-independent (Parseval): sum|FFT|^2 = n_fft * sum|I|^2.
        self.total_power = self.n_fft * self.n / self.norm2
        self.seuil_eta = seuil_eta_effectif(self.dx_tilde, self.dx_tilde)

    # ---------------- spectrum ----------------
    def currents_to_power(self, currents: np.ndarray) -> np.ndarray:
        """Currents (B, n) or (n,) -> normalized power on the shifted FFT grid."""
        I = np.atleast_2d(np.asarray(currents, dtype=np.complex128)) * self.ramp[None, :]
        spec = np.fft.fft(I, n=self.n_fft, axis=-1)
        P = np.fft.fftshift(np.abs(spec) ** 2 / self.norm2, axes=-1)
        return P[0] if np.asarray(currents).ndim == 1 else P

    def power(self, bits: np.ndarray) -> np.ndarray:
        return self.currents_to_power(bits_to_currents(bits))

    # ---------------- metrics ----------------
    def metrics_from_power(self, P: np.ndarray) -> ExactMetrics:
        P2 = np.atleast_2d(P)
        vis = P2[..., self.visible]
        peak = vis.max(axis=-1)
        mean_lin = (P2 * self.trap_weights).sum(axis=-1) * self.du / 2.0
        dmax = 10.0 * np.log10(np.maximum(peak, 1e-300) / np.maximum(mean_lin, 1e-300))
        eta = vis.sum(axis=-1) / np.maximum(P2.sum(axis=-1), 1e-300)
        peak_red = -10.0 * np.log10(np.maximum(peak, 1e-300))
        return ExactMetrics(dmax, peak_red, eta, peak)

    def evaluate(self, bits: np.ndarray) -> ExactMetrics:
        return self.metrics_from_power(self.power(bits))

    def score(self, bits: np.ndarray) -> np.ndarray:
        m = self.evaluate(bits)
        return penalized_dmax(m.dmax_db, m.eta_vis, self.seuil_eta)

    # ---------------- incremental refinement helpers ----------------
    def af_from_currents(self, currents: np.ndarray) -> np.ndarray:
        """Target complex spectrum AF(u) = sum I_n exp(j 2 pi dx~ n (u - u_s)) / N."""
        I = np.asarray(currents, dtype=np.complex128) * self.ramp
        spec = np.fft.fftshift(np.fft.fft(I, n=self.n_fft))
        return np.conj(spec) / self.n

    def metrics_from_af(self, af: np.ndarray) -> ExactMetrics:
        """Metrics from a (possibly stacked, last axis = grid) complex spectrum array."""
        af2 = np.atleast_2d(af)
        P = np.abs(af2) ** 2  # af already carries the 1/N normalization
        return self.metrics_from_power(P)

    def eta_from_visible_energy(self, vis_energy: np.ndarray) -> np.ndarray:
        """eta_vis from the visible-band energy only (total is Parseval-constant)."""
        return np.asarray(vis_energy) / self.total_power


class ExactJudge2D:
    """Official-style 2D judge on the FFT box, with solid-angle weighted Dmax."""

    def __init__(
        self,
        nx: int,
        ny: int,
        dx_tilde: float = 0.5,
        dy_tilde: float = 0.5,
        theta_inc_deg: float = 0.0,
        phi_inc_deg: float = 0.0,
        n_fft: int = N_FFT_2D,
        n_theta: int = N_THETA_QUAD,
        n_phi: int = N_PHI_QUAD,
    ) -> None:
        self.nx, self.ny = int(nx), int(ny)
        self.dx_tilde, self.dy_tilde = float(dx_tilde), float(dy_tilde)
        self.nfx = self.nfy = int(n_fft)
        self.u = np.fft.fftshift(np.fft.fftfreq(self.nfx, d=self.dx_tilde))  # columns (x)
        self.v = np.fft.fftshift(np.fft.fftfreq(self.nfy, d=self.dy_tilde))  # rows (y)
        self.visible = (self.v[:, None] ** 2 + self.u[None, :] ** 2) <= 1.0 + 1e-12
        # Incidence ramp exp(-j 2 pi (dx~ n u_s + dy~ m v_s)).
        th, ph = np.radians(theta_inc_deg), np.radians(phi_inc_deg)
        self.us = float(np.sin(th) * np.cos(ph))
        self.vs = float(np.sin(th) * np.sin(ph))
        n_idx = np.arange(self.nx, dtype=np.float64)[None, :]
        m_idx = np.arange(self.ny, dtype=np.float64)[:, None]
        # Signe + : voir ExactJudge1D (coherence avec self.ex / self.ey de l'affinage).
        self.ramp = np.exp(
            +1j * 2.0 * np.pi * (self.dx_tilde * n_idx * self.us + self.dy_tilde * m_idx * self.vs)
        ).astype(np.complex128)
        # Solid-angle weights scattered bilinearly onto the FFT grid (port of
        # affinage_2d.Critere2D weight construction).
        self.weights = self._hemisphere_weights(n_theta, n_phi)
        self.norm2 = float(self.nx * self.ny) ** 2
        self.total_power = float(self.nfx) * float(self.nfy) * (self.nx * self.ny) / self.norm2
        self.seuil_eta = seuil_eta_effectif(self.dx_tilde, self.dy_tilde)
        # Separable per-axis phases restricted to the visible disc (kept-grid layout),
        # used by the incremental 2D bit-flip refinement.
        self.iv, self.iu = np.nonzero(self.visible)
        self.ex = np.exp(
            1j * 2.0 * np.pi * self.dx_tilde * np.arange(self.nx)[:, None] * (self.u[None, :] - self.us)
        ).astype(np.complex64) / np.sqrt(float(self.nx * self.ny))   # (nx, nfx)
        self.ey = np.exp(
            1j * 2.0 * np.pi * self.dy_tilde * np.arange(self.ny)[:, None] * (self.v[None, :] - self.vs)
        ).astype(np.complex64) / np.sqrt(float(self.nx * self.ny))   # (ny, nfy)
        self.w_kept = self.weights[self.iv, self.iu]

    def _hemisphere_weights(self, n_theta: int, n_phi: int) -> np.ndarray:
        """Solid-angle quadrature scattered onto the (v, u) FFT grid, normalized to sum 1."""
        th = np.linspace(0.0, np.pi / 2.0, n_theta)
        edges = np.concatenate(([0.0], (th[:-1] + th[1:]) / 2.0, [np.pi / 2.0]))
        w_th = np.cos(edges[:-1]) - np.cos(edges[1:])
        ph = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
        dom = (w_th[:, None] * (2.0 * np.pi / n_phi) * np.ones((1, n_phi))).ravel()
        uq = (np.sin(th)[:, None] * np.cos(ph)[None, :]).ravel()
        vq = (np.sin(th)[:, None] * np.sin(ph)[None, :]).ravel()
        a = np.zeros((len(self.v), len(self.u)))
        u, v = self.u, self.v
        fu = np.clip((uq - u[0]) / (u[1] - u[0]), 0, len(u) - 1.000001)
        fv = np.clip((vq - v[0]) / (v[1] - v[0]), 0, len(v) - 1.000001)
        iu, iv = np.floor(fu).astype(int), np.floor(fv).astype(int)
        tu, tv = fu - iu, fv - iv
        for di, dj, c in (
            (0, 0, (1 - tv) * (1 - tu)), (0, 1, (1 - tv) * tu),
            (1, 0, tv * (1 - tu)), (1, 1, tv * tu),
        ):
            np.add.at(a, (iv + di, iu + dj), dom * c)
        return a / a.sum()

    # ---------------- spectrum ----------------
    def _grid_batch(self, arr: np.ndarray):
        """Normalize bit/current layouts to (B, ny, nx) (accepts flattened batches)."""
        a = np.asarray(arr)
        cells = self.nx * self.ny
        if a.size % cells:
            raise ValueError(f"pattern has {a.size} bits, expected a multiple of {cells}")
        if a.ndim == 2 and a.shape == (self.ny, self.nx):
            return a[None, :, :], True
        b = max(1, a.size // cells)
        return a.reshape(b, self.ny, self.nx), False

    def currents_to_power(self, currents: np.ndarray) -> np.ndarray:
        """Currents (B, ny, nx) / (ny, nx) / flattened batches -> normalized FFT power."""
        rows, single = self._grid_batch(currents)
        I = rows.astype(np.complex128) * self.ramp[None, :, :]
        spec = np.fft.fft2(I, s=(self.nfy, self.nfx), axes=(-2, -1))
        P = np.fft.fftshift(np.abs(spec) ** 2 / self.norm2, axes=(-2, -1))
        return P[0] if single else P

    def power(self, bits: np.ndarray) -> np.ndarray:
        return self.currents_to_power(bits_to_currents(bits))

    # ---------------- metrics ----------------
    def metrics_from_power(self, P: np.ndarray) -> ExactMetrics:
        P2 = np.atleast_3d(P) if np.asarray(P).ndim >= 3 else np.asarray(P)[None, :, :]
        vis = np.where(self.visible[None, :, :], P2, 0.0)
        peak = vis.max(axis=(-2, -1))
        mean_lin = (P2 * self.weights[None, :, :]).sum(axis=(-2, -1))
        dmax = 10.0 * np.log10(np.maximum(peak, 1e-300) / np.maximum(mean_lin, 1e-300))
        eta = vis.sum(axis=(-2, -1)) / np.maximum(P2.sum(axis=(-2, -1)), 1e-300)
        peak_red = -10.0 * np.log10(np.maximum(peak, 1e-300))
        return ExactMetrics(dmax, peak_red, eta, peak)

    def evaluate(self, bits: np.ndarray) -> ExactMetrics:
        return self.metrics_from_power(self.power(bits))

    def score(self, bits: np.ndarray) -> np.ndarray:
        m = self.evaluate(bits)
        return penalized_dmax(m.dmax_db, m.eta_vis, self.seuil_eta)

    def evaluate_chunked(self, bits: np.ndarray, chunk: int = 8) -> ExactMetrics:
        """Batch evaluation with bounded memory (large 2D populations)."""
        rows, single = self._grid_batch(bits)
        outs = [self.metrics_from_power(self.power(rows[d:d + chunk]))
                for d in range(0, len(rows), chunk)]
        cat = ExactMetrics(
            dmax_db=np.concatenate([o.dmax_db for o in outs]),
            peak_reduction_db=np.concatenate([o.peak_reduction_db for o in outs]),
            eta_vis=np.concatenate([o.eta_vis for o in outs]),
            peak_lin=np.concatenate([o.peak_lin for o in outs]),
        )
        if single:
            return ExactMetrics(
                dmax_db=cat.dmax_db[:1], peak_reduction_db=cat.peak_reduction_db[:1],
                eta_vis=cat.eta_vis[:1], peak_lin=cat.peak_lin[:1],
            )
        return cat

    def score(self, bits: np.ndarray, chunk: int = 8) -> np.ndarray:
        m = self.evaluate_chunked(bits, chunk=chunk)
        return penalized_dmax(m.dmax_db, m.eta_vis, self.seuil_eta)

    # ---------------- incremental refinement helpers ----------------
    def af_from_currents(self, currents: np.ndarray) -> np.ndarray:
        """Target spectrum AF(u, v) (full shifted grid), normalized by Ncells."""
        I = np.asarray(currents, dtype=np.complex128) * self.ramp
        spec = np.fft.fftshift(np.fft.fft2(I, s=(self.nfy, self.nfx)))
        return np.conj(spec) / float(self.nx * self.ny)

    def af_kept(self, currents: np.ndarray) -> np.ndarray:
        """Spectrum restricted to the visible-disc grid points (refinement layout)."""
        full = self.af_from_currents(currents)
        return full[self.iv, self.iu]

    def metrics_from_kept_af(self, af_kept: np.ndarray) -> ExactMetrics:
        """Metrics from a (kept-points,) complex spectrum vector.

        The solid-angle mean only involves visible points (weights vanish outside
        the disc) and the total spectrum energy is Parseval-constant, so eta_vis
        follows from the visible-band energy alone.
        """
        af = np.atleast_2d(np.asarray(af_kept, dtype=np.complex128))
        P = np.abs(af) ** 2  # af already normalized by Ncells
        peak = P.max(axis=-1)
        mean_lin = P @ self.w_kept
        vis_energy = P.sum(axis=-1)
        eta = vis_energy / self.total_power
        dmax = 10.0 * np.log10(np.maximum(peak, 1e-300) / np.maximum(mean_lin, 1e-300))
        peak_red = -10.0 * np.log10(np.maximum(peak, 1e-300))
        return ExactMetrics(dmax, peak_red, eta, peak)

    def score_from_kept_af(self, af_kept: np.ndarray) -> np.ndarray:
        m = self.metrics_from_kept_af(af_kept)
        return penalized_dmax(m.dmax_db, m.eta_vis, self.seuil_eta)


def build_exact_judge(
    cfg: Config,
    theta_inc_deg: float = 0.0,
    phi_inc_deg: float = 0.0,
    n_fft: Optional[int] = None,
):
    """Build the 1D or 2D exact judge matching a project configuration.

    The pitch is taken in units of the wavelength exactly as in the partner's
    scripts: dx~ = cfg.physics.dx_factor, dy~ = dy_factor * dx_factor (both 0.5
    by default, i.e. dx = dy = lambda / 2).
    """
    dx_tilde = float(cfg.physics.dx_factor)
    dy_tilde = float(cfg.physics.dy_factor) * dx_tilde
    if cfg.is_1d:
        return ExactJudge1D(
            n=cfg.size, dx_tilde=dx_tilde,
            theta_inc_deg=theta_inc_deg, n_fft=n_fft or N_FFT_1D,
        )
    return ExactJudge2D(
        nx=cfg.size, ny=cfg.size, dx_tilde=dx_tilde, dy_tilde=dy_tilde,
        theta_inc_deg=theta_inc_deg, phi_inc_deg=phi_inc_deg, n_fft=n_fft or N_FFT_2D,
    )
