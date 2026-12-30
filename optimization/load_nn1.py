"""Read-only loader of the partner's NN1 artifacts (codes, matrices, models).

Everything is read from the partner folder and converted to the bit convention
used by ``ms_diffusion_ai`` (uint8 arrays with values {0,1}, bit 1 = phase 180
degrees, exactly like the partner's stored ``bits`` fields). Nothing is ever
written into the partner folder.

Artifacts per size N (folder ``resultats_N<N>/``):
  * ``separable_2d_resultat.json`` -> ``sequences_1D``: NN1(+tirages/affinage)
    sequences with their official 1D Dmax;
  * ``matrice_2d_separable.npy``  -> best separable N x N coding matrix;
  * ``nn1.pt`` / ``nn2.pt``        -> torch state dicts (tandem architecture);
  * ``base1d_*.npz``               -> bits / types / target diagrams (IA grid),
    used to run genuine NN1 inferences as extra warm-start codes.

Root artifacts:
  * ``affinage_2d_meilleure.npy``  + ``affinage_2d_resultat.json`` -> locally
    refined 100 x 100 matrix and the configuration it was refined for.
    The recorded configuration is dx/lambda=0.45, dy/lambda=0.30,
    theta_inc=30 deg, phi_inc=0 deg; it is therefore not assumed to use the
    benchmark's dx=dy=lambda/2 normal-incidence configuration. Frequency is
    not recorded in this metadata and must not be inferred.
  * ``resume_tailles.json``        -> official reference Dmax per size, used to
    validate the re-implemented exact judge.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

DEFAULT_PARTNER_DIR = (
    r"C:\Users\Youssef Lamine\Downloads\tache 2 reseau separable_partie1\tache 2 reseau separable"
)
PARTNER_DIR_ENV = "MS_PARTNER_DIR"
FLOOR_DB = -40.0  # partner diagram floor, p_db in [-40, 0] dB -> target y = p_db / 40


def partner_dir(explicit: Optional[str] = None) -> str:
    d = explicit or os.environ.get(PARTNER_DIR_ENV) or DEFAULT_PARTNER_DIR
    if not os.path.isdir(d):
        raise FileNotFoundError(f"partner folder not found: {d}")
    return d


# ---------------------------------------------------------------------------
# Low-level readers
# ---------------------------------------------------------------------------
def _read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _as_bits(arr: np.ndarray) -> np.ndarray:
    b = np.asarray(arr).astype(np.uint8).ravel()
    if not np.all((b == 0) | (b == 1)):
        raise ValueError("partner artifact contains values other than 0/1")
    return b


def discover_sizes(base: Optional[str] = None) -> List[int]:
    """Sizes with a partner results folder, ascending (16, 32, 50, 64, 100, 128)."""
    root = partner_dir(base)
    sizes = []
    for name in os.listdir(root):
        full = os.path.join(root, name)
        if os.path.isdir(full) and name.startswith("resultats_N"):
            try:
                sizes.append(int(name[len("resultats_N"):]))
            except ValueError:
                continue
    return sorted(set(sizes))


def load_sequences(base: Optional[str] = None, n: Optional[int] = None,
                   path: Optional[str] = None) -> "NN1Sequences":
    """NN1 1D sequences stored per size (or from an explicit JSON path)."""
    if path is None:
        root = partner_dir(base)
        if n is None:
            raise ValueError("give either n or path")
        path = os.path.join(root, f"resultats_N{n}", "separable_2d_resultat.json")
    data = _read_json(path)
    seqs: List[np.ndarray] = []
    dmax: List[float] = []
    origins: List[str] = []
    for entry in data.get("sequences_1D", []):
        seqs.append(_as_bits(entry["bits"]))
        dmax.append(float(entry.get("Dmax_1D_officielle", float("nan"))))
        origins.append(str(entry.get("origine", "")))
    sizes = sorted({len(s) for s in seqs})
    if len(sizes) > 1:
        raise ValueError(f"inconsistent sequence lengths: {sizes}")
    return NN1Sequences(n=sizes[0] if sizes else 0, bits=np.stack(seqs) if seqs else
                        np.zeros((0, 0), dtype=np.uint8),
                        dmax_officielle=np.asarray(dmax, dtype=float),
                        origins=origins)


def load_matrix(base: Optional[str] = None, n: Optional[int] = None,
                path: Optional[str] = None) -> np.ndarray:
    """Best separable N x N coding matrix stored by separable_2d.py."""
    if path is None:
        root = partner_dir(base)
        if n is None:
            raise ValueError("give either n or path")
        path = os.path.join(root, f"resultats_N{n}", "matrice_2d_separable.npy")
    B = np.asarray(np.load(path, allow_pickle=False))
    if B.ndim != 2 or not np.all((B == 0) | (B == 1)):
        raise ValueError(f"unexpected matrix content in {path}")
    return B.astype(np.uint8)


def load_matrix_metrics(base: Optional[str] = None, n: Optional[int] = None,
                        path: Optional[str] = None) -> Dict[str, float]:
    """Official 2D metrics recorded for the stored separable matrix (validation target)."""
    if path is None:
        root = partner_dir(base)
        path = os.path.join(root, f"resultats_N{n}", "separable_2d_resultat.json")
    data = _read_json(path)
    m = dict(data["meilleure"]["metriques_2D"])
    return {k: float(v) for k, v in m.items()}


def load_refined_matrix(base: Optional[str] = None) -> Tuple[np.ndarray, Dict[str, object]]:
    """Locally bit-flip refined matrix (root artifact) + its recorded configuration.

    The root metadata explicitly records dx/lambda=0.45, dy/lambda=0.30,
    theta_inc=30 deg and phi_inc=0 deg for this 100x100 refinement.  No
    frequency is present in the metadata, and this function does not invent one.
    ``ms_diffusion_ai`` may use the code as a warm start while keeping the
    benchmark's own stated judge configuration; this is an alignment change,
    not a claim that the source and benchmark are physically identical.
    """
    root = partner_dir(base)
    B = np.asarray(np.load(os.path.join(root, "affinage_2d_meilleure.npy"), allow_pickle=False))
    if B.ndim != 2 or not np.all((B == 0) | (B == 1)):
        raise ValueError("unexpected content in affinage_2d_meilleure.npy")
    cfg = _read_json(os.path.join(root, "affinage_2d_resultat.json"))
    return B.astype(np.uint8), cfg


def load_reference_dmax(base: Optional[str] = None) -> Dict[int, Dict[str, float]]:
    """Official reference Dmax per size, as recorded in resume_tailles.json."""
    root = partner_dir(base)
    rows = _read_json(os.path.join(root, "resume_tailles.json"))
    out: Dict[int, Dict[str, float]] = {}
    for row in rows:
        refs = {}
        for k, v in row.get("references_1D", {}).items():
            refs[k] = float(v)
        for k, v in row.get("references_2D", {}).items():
            refs[f"{k}"] = float(v)  # distinct names from the 1D references
        out[int(row["N"])] = refs
    return out


def load_base(base: Optional[str] = None, n: Optional[int] = None,
              path: Optional[str] = None) -> "NN1Base":
    """Partner 1D dataset (bits, family types, target diagrams on the IA grid)."""
    root = partner_dir(base)
    if path is None:
        if n is None:
            raise ValueError("give either n or path")
        hits = sorted(glob.glob(os.path.join(root, f"resultats_N{n}", "base1d_N{n}_*.npz")))
        if not hits:  # glob can miss on exotic folder names: fall back to listing
            d = os.path.join(root, f"resultats_N{n}")
            hits = [os.path.join(d, f) for f in sorted(os.listdir(d))
                    if f.startswith(f"base1d_N{n}_") and f.endswith(".npz")]
        if not hits:
            raise FileNotFoundError(f"no base1d npz for N={n}")
        path = hits[0]
    with np.load(path, allow_pickle=False) as d:
        bits = np.asarray(d["bits"], dtype=np.uint8)
        types = np.asarray(d["types"]).astype(str)
        p_db = np.asarray(d["p_db"], dtype=np.float32)
    return NN1Base(n=bits.shape[1], bits=bits, types=types, p_db=p_db)


# ---------------------------------------------------------------------------
# Torch model (tandem NN1): diagram target -> probabilities -> bits
# ---------------------------------------------------------------------------
def _build_nn1_from_state(state: dict):
    """Rebuild the partner's NN1 (Sequential Linear/ReLU .../Sigmoid) from a state dict.

    The partner stores the state dict of a module holding a ``reseau`` attribute,
    so the rebuilt wrapper keeps the same key names (``reseau.*``).
    """
    import torch
    import torch.nn as nn

    class _TandemNN1(nn.Module):
        def __init__(self, reseau: nn.Sequential) -> None:
            super().__init__()
            self.reseau = reseau

        def forward(self, x):
            return self.reseau(x)

    linear_keys = sorted(
        (k for k in state if k.endswith(".weight") and state[k].ndim == 2),
        key=lambda k: int(k.split(".")[1]),
    )
    if not linear_keys:
        raise ValueError("state dict contains no Linear weights")
    layers = []
    prev = int(state[linear_keys[0]].shape[1])
    for k in linear_keys[:-1]:
        out_dim = int(state[k].shape[0])
        layers += [nn.Linear(prev, out_dim), nn.ReLU()]
        prev = out_dim
    out_dim = int(state[linear_keys[-1]].shape[0])
    layers += [nn.Linear(prev, out_dim), nn.Sigmoid()]  # tandem NN1 output activation
    model = _TandemNN1(nn.Sequential(*layers))
    model.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, int(state[linear_keys[0]].shape[1]), out_dim


def load_nn1_model(base: Optional[str] = None, n: Optional[int] = None,
                   path: Optional[str] = None):
    """Load nn1.pt for a size; returns (torch module, input_dim L, output_dim N) or None."""
    try:
        import torch
    except ImportError:
        return None
    if path is None:
        root = partner_dir(base)
        if n is None:
            raise ValueError("give either n or path")
        path = os.path.join(root, f"resultats_N{n}", "nn1.pt")
    if not os.path.exists(path):
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items()}  # plain dict of tensors
    model, in_dim, out_dim = _build_nn1_from_state(state)
    if out_dim != n:
        raise ValueError(f"nn1.pt outputs {out_dim} cells, expected {n}")
    return model, in_dim, out_dim


def nn1_inference_codes(base: Optional[str] = None, n: Optional[int] = None,
                        k: int = 8) -> np.ndarray:
    """Run the genuine partner NN1 on diffuse target diagrams; returns (k, n) bits.

    Targets come from the partner's own base (``diffus`` rows, never trained on as
    such by us) and are mapped to the tandem's [-1, 0] scale exactly as the partner
    does (y = p_db / 40). Probabilities p >= 0.5 become bit 1 (phase 180 deg).
    """
    import torch

    loaded = load_nn1_model(base=base, n=n)
    if loaded is None:
        return np.zeros((0, n or 0), dtype=np.uint8)
    model, in_dim, _ = loaded
    ds = load_base(base=base, n=n)
    idx = np.flatnonzero(ds.types == "diffus")[:k]
    if len(idx) == 0:
        idx = np.arange(min(k, len(ds.bits)))
    y = np.clip(ds.p_db[idx] / (-FLOOR_DB), -1.0, 0.0).astype(np.float32)
    if y.shape[1] != in_dim:
        raise ValueError(f"base diagram length {y.shape[1]} != nn1 input {in_dim}")
    codes = []
    with torch.no_grad():
        for d in range(0, len(y), 128):
            p = model(torch.from_numpy(y[d:d + 128])).cpu().numpy()
            codes.append((p >= 0.5).astype(np.uint8))
    return np.concatenate(codes)[:k]


# ---------------------------------------------------------------------------
# Warm-start populations for the GA
# ---------------------------------------------------------------------------
def _dedup(bits_list: List[np.ndarray]) -> List[np.ndarray]:
    seen, out = set(), []
    for b in bits_list:
        key = np.asarray(b, dtype=np.uint8).tobytes()
        if key in seen:
            continue
        seen.add(key)
        out.append(np.asarray(b, dtype=np.uint8))
    return out


def _dedup_named(seeds: List[np.ndarray], names: List[str]) -> Tuple[List[np.ndarray], List[str]]:
    """Like _dedup, but keeps each name aligned with its code."""
    seen, out_s, out_n = set(), [], []
    for b, nm in zip(seeds, names):
        b = np.asarray(b, dtype=np.uint8)
        key = (b.shape, b.tobytes())
        if key in seen:
            continue
        seen.add(key)
        out_s.append(b)
        out_n.append(nm)
    return out_s, out_n


def warmstart_population_1d(base: Optional[str] = None, n: Optional[int] = None,
                            pop: int = 64, nn1_codes: int = 8,
                            seed: int = 0, include_refs: bool = True) -> Tuple[np.ndarray, List[str]]:
    """1D GA initial population: NN1 codes first, references (if include_refs), then random."""
    from physics.reference_codes import rudin_shapiro_1d

    names: List[str] = []
    seeds: List[np.ndarray] = []
    seqs = load_sequences(base=base, n=n)
    if len(seqs.bits):
        for j, b in enumerate(seqs.bits):
            seeds.append(b)
            names.append(f"NN1 sequence {j}")
    try:
        inf = nn1_inference_codes(base=base, n=n, k=nn1_codes)
        for j in range(len(inf)):
            seeds.append(inf[j])
            names.append(f"NN1 inference {j}")
    except Exception:
        pass  # torch/model artifact unavailable for this size: documented, not fatal
    if include_refs:
        seeds.append(rudin_shapiro_1d(seqs.n or n))
        names.append("Rudin-Shapiro")
    seeds, names = _dedup_named(seeds, names)
    seeds, names = seeds[:pop], names[:pop]
    rng = np.random.default_rng(seed)
    population = rng.integers(0, 2, size=(pop, seeds[0].size if seeds else n)).astype(np.int8)
    for i, b in enumerate(seeds):
        population[i] = b.astype(np.int8)
    return population, names


def warmstart_population_2d(base: Optional[str] = None, n: Optional[int] = None,
                            pop: int = 32, seed: int = 0,
                            nn1_pairs: int = 8, include_refs: bool = True) -> Tuple[np.ndarray, List[str]]:
    """2D GA initial population: partner matrices / separable NN1 codes, RS (if include_refs), then random."""
    from physics.reference_codes import outer_product_2d, rudin_shapiro_1d

    names: List[str] = []
    seeds: List[np.ndarray] = []
    mat = load_matrix(base=base, n=n)
    seeds.append(mat)
    names.append("Matrice IA separable (binome)")
    seqs = load_sequences(base=base, n=n)
    if len(seqs.bits):
        order = list(np.argsort(seqs.dmax_officielle))
        pairs = [(i, i) for i in order[:2]]
        pairs += [(order[0], j) for j in order[2:2 + max(0, nn1_pairs - len(pairs))]]
        for a, b in pairs[:nn1_pairs]:
            seeds.append(outer_product_2d(seqs.bits[a], seqs.bits[b]))
            names.append(f"Produit externe NN1 ({a},{b})")
    if include_refs:
        seeds.append(outer_product_2d(rudin_shapiro_1d(n), rudin_shapiro_1d(n)))
        names.append("Golay-RS separable (reproduit)")
    if n == 100:
        refined, _cfg = load_refined_matrix(base=base)
        seeds.append(refined)
        names.append("Matrice affinee 100x100 (binome, config dx=.45/dy=.3/30deg)")
    seeds, names = _dedup_named(seeds, names)
    kept = [(s, nm) for s, nm in zip(seeds, names) if s.shape == (n, n)][:pop]
    seeds, names = [s for s, _ in kept], [nm for _, nm in kept]
    rng = np.random.default_rng(seed)
    population = rng.integers(0, 2, size=(pop, n, n)).astype(np.int8)
    for i, b in enumerate(seeds):
        population[i] = b.astype(np.int8)
    return population, names


# ---------------------------------------------------------------------------
# Small container types
# ---------------------------------------------------------------------------
@dataclass
class NN1Sequences:
    n: int
    bits: np.ndarray          # (K, n) uint8
    dmax_officielle: np.ndarray  # (K,) official 1D Dmax of each sequence
    origins: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.bits)


@dataclass
class NN1Base:
    n: int
    bits: np.ndarray   # (S, n) uint8
    types: np.ndarray  # (S,) str
    p_db: np.ndarray   # (S, L) float32 target diagrams (dB, IA grid)
