"""Sequences de Golay 1D exactes pour les longueurs N = 2^a * 10^b * 26^c.

Construction classique (hors simulateur officiel) :
  - paires de base de longueur 1, 10 et 26 ;
  - produit de Turyn : paires de longueurs m et n -> paire de longueur m * n ;
  - doublement (concatenation) : (a, b) -> (a|b, a|-b), longueur 2n.
Chaque paire produite est verifiee : somme des autocorrelations = 2N a l'origine, 0 ailleurs.
Une sequence de Golay garantit Dmax <= 3,01 dB (1D, dx = lambda/2).
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

_P10 = (np.array([1, 1, -1, 1, -1, 1, -1, -1, 1, 1]),
        np.array([1, 1, -1, 1, 1, 1, 1, 1, -1, -1]))
_P26 = (np.array([1, 1, 1, 1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, 1, 1, -1, -1, 1, 1, 1]),
        np.array([1, 1, 1, 1, -1, 1, 1, -1, -1, 1, -1, 1, 1, 1, 1, 1, -1, 1, -1, -1, -1, 1, 1, -1, -1, -1]))


def est_paire_golay(a: np.ndarray, b: np.ndarray) -> bool:
    s = np.correlate(a, a, "full") + np.correlate(b, b, "full")
    s[len(a) - 1] -= 2 * len(a)
    return bool(np.all(s == 0))


def _turyn(p, q):
    """Paires (a, b) de longueur m et (c, d) de longueur n -> paire de longueur m * n."""
    a, b = p
    c, d = q
    e, f = (a + b) // 2, (a - b) // 2
    for C, D in ((c, d), (c[::-1], d), (c, d[::-1]), (c[::-1], d[::-1])):
        A = np.kron(C, e) + np.kron(D, f)
        for B in (np.kron(D, e) - np.kron(C, f), np.kron(D[::-1], e) - np.kron(C[::-1], f),
                  (np.kron(D, e) - np.kron(C, f))[::-1]):
            if set(np.unique(A)) <= {-1, 1} and set(np.unique(B)) <= {-1, 1} and est_paire_golay(A, B):
                return A, B
    return None


def paire_golay(n: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Paire de Golay (+1/-1) de longueur n, ou None si n n'est pas de la forme 2^a 10^b 26^c."""
    reste, nb10, nb26, nb2 = n, 0, 0, 0
    for base in (26, 10):
        while reste % base == 0:
            reste //= base
            if base == 26:
                nb26 += 1
            else:
                nb10 += 1
    while reste % 2 == 0:
        reste //= 2
        nb2 += 1
    if reste != 1 or n < 1:
        return None
    paire = (np.array([1]), np.array([1]))
    for base, k in ((_P26, nb26), (_P10, nb10)):
        if not est_paire_golay(*base):
            return None
        for _ in range(k):
            paire = base if len(paire[0]) == 1 else _turyn(paire, base)
            if paire is None:
                return None
    for _ in range(nb2):
        a, b = paire
        paire = (np.concatenate([a, b]), np.concatenate([a, -b]))
    return paire if est_paire_golay(*paire) else None


def golay_1d_bits(n: int) -> Optional[np.ndarray]:
    """Premiere sequence de la paire, en bits {0,1} (bit 1 = phase 180 deg), ou None."""
    p = paire_golay(n)
    if p is None:
        return None
    return ((1 - p[0]) // 2).astype(np.uint8)
