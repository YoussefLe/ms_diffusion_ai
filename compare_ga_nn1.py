"""Fair benchmark: genetic algorithm with a random start vs an NN1 warm start.

Both methods are optimized by the SAME exact physical judge re-implemented from
the partner's documented formulas (physics/exact_judge.py) and validated against
the partner's recorded official metrics (see tests/test_nn1_integration.py):

    * Dmax  : 10 log10(peak over the visible domain / solid-angle weighted mean
              over the hemisphere in 2D, trapezoidal mean over u in 1D);
    * PeakRed: positive magnitude of the peak reduction w.r.t. the PEC surface
              (equivalent to -rcsr_db of the project's own simulator);
    * eta_vis: fraction of the radiated spectrum energy inside the visible
              domain; codes below the 0.60 threshold (checkerboard trap sending
              the energy into grating lobes outside the visible disc) are
              strongly penalized in the GA fitness.

Budget fairness: identical population size, number of generations (hence the same
number of physics evaluations), identical GA operators, and identical RNG seeds
for both methods; only the initial population differs. The NN1 warm start seeds
the population with the partner's NN1 codes (stored sequences, NN1 inference on
the partner's own diffuse target diagrams, separable outer products in 2D,
stored/refined partner matrices) plus the reproduced Rudin-Shapiro reference,
the rest being random for diversity. An optional local bit-flip refinement (port
of the partner's routine) is applied to the best code of each method and
reported as an extra row with its additional evaluation budget.

Outputs: outputs/comparison_ga_vs_nn1.json, outputs/comparison_ga_vs_nn1.csv and
300 DPI figures in outputs/figures/ (convergence, final metrics, best patterns).

Usage:
    python compare_ga_nn1.py                 # full benchmark (all partner sizes)
    python compare_ga_nn1.py --quick          # smoke run on N=16 only
    python compare_ga_nn1.py --skip-2d --skip-refine
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import Config, seed_everything
from optimization.load_nn1 import (
    discover_sizes,
    load_matrix,
    load_matrix_metrics,
    load_refined_matrix,
    load_sequences,
    partner_dir,
    warmstart_population_1d,
    warmstart_population_2d,
)
from optimization.local_refine import refine_1d, refine_2d
from optimization.optimizers import ExactOptResult, genetic_algorithm_exact
from physics.exact_judge import ExactJudge1D, ExactJudge2D
from physics.reference_codes import rudin_shapiro_1d, rudin_shapiro_2d
from physics import official_backend as ob
from physics.golay_1d import references_turyn_1d, references_turyn_2d


def _refs_1d(n: int) -> dict:
    """References 1D : officielles (Rudin-Shapiro, MPS) + Golay exact (construction de Turyn)."""
    refs = dict(ob.official_references_1d(n))
    refs.update(references_turyn_1d(n))
    return refs


def _refs_2d(n: int) -> dict:
    """References 2D : officielles (Golay-RS, Luke, MPS) + Golay exacts separable et non separable."""
    refs = dict(ob.official_references_2d(n))
    refs.update(references_turyn_2d(n))
    return refs

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"

METHOD_RANDOM = "GA depart aleatoire"
METHOD_NN1 = "GA depart NN1"
METHOD_RANDOM_REFINED = "GA aleatoire + affinage local"
METHOD_NN1_REFINED = "GA NN1 + affinage local"
METHOD_NN1_REFS = "GA depart NN1 + refs officielles"
METHOD_NN1_REFS_REFINED = "GA NN1 + refs officielles + affinage local"
REF_RS = "Reference Rudin-Shapiro (reproduite)"
REF_RS2D = "Reference Golay-RS separable (reproduite)"
CTX_NN1_SEQ = "NN1 sequence stockee (sans GA)"

# Reglages du GA modifiables en ligne de commande (vide = reglages d'origine).
GA_OVERRIDES: dict = {}
CTX_BINOME_MAT = "Matrice IA separable du binome (sans GA)"

ALIGNMENT_NOTES = {
    "simulateur_exact": (
        "metasurface_sim (package des collegues du binome) absent de la machine ; "
        "juge exact reimplemente depuis les formules documentees chez le binome "
        "(simulateur_1d.py, affinage_2d.py, verifier_matrice.py) et valide contre ses "
        "metriques officielles enregistrees (ecarts <= 0.03 dB, eta_vis <= 1e-3)."
    ),
    "conventions": (
        "bits {0,1}, bit 1 = phase 180 deg, I = 1 - 2B ; dx = dy = lambda/2 ; "
        "incidence normale (alignee sur simulateur_1d.py et separable_2d.py) ; "
        "spectre FFT n_fft = 1024 (1D) / 512 (2D) ; PeakRed = magnitude positive de "
        "10 log10(P_pic / Ncells^2) ; eta_vis = energie du disque visible / energie "
        "totale de la boite FFT |u| <= 1/(2 dx~) ; seuil 0.60 ajuste au pas."
    ),
    "references": (
        "MPS-MaxMF / MPS-Alt / Golay 2D Luke : generateurs du package absent, non "
        "reproduits localement (documente). Rudin-Shapiro 1D et Golay-RS separable 2D "
        "(produit externe) reproduits et valides contre resume_tailles.json."
    ),
    "matrice_affinee_100": (
        "affinage_2d_meilleure.npy (binome) a ete affinee pour dx=0.45, dy=0.30, "
        "theta_inc=30 deg, phi_inc=0 deg ; aucune frequence n'est renseignee dans "
        "ses metadonnees. Ici elle n'est utilisee que comme code binaire de depart "
        "pour le GA 2D a N=100 avec la configuration explicite du benchmark "
        "(dx=dy=0.5, incidence normale); ces configurations ne sont pas declarees identiques."
    ),
}


def _row(dim: str, n: int, method: str, dmax: float, peak_red: float, eta: float,
         evals: int, elapsed: float, seed: int, feasible: bool,
         extra: Optional[dict] = None) -> dict:
    return {
        "dimension": dim,
        "N": int(n),
        "method": method,
        "Dmax_db": round(float(dmax), 4),
        "PeakRed_db": round(float(peak_red), 4),
        "eta_vis": round(float(eta), 4),
        "physics_evals": int(evals),
        "elapsed_s": round(float(elapsed), 2),
        "feasible": bool(feasible),
        "seed": int(seed),
        "judge_backend": "local_reimplementation",
        "extra": extra or {},
    }


def _row_from_metrics(dim, n, method, m, evals, elapsed, seed, feasible, extra=None) -> dict:
    return _row(dim, n, method, float(m["directivity_max_db"]), float(m["peak_reduction_db"]),
                float(m["eta_vis"]), evals, elapsed, seed, feasible, extra)


def _res_row(dim, n, method, res: ExactOptResult, seed, extra=None) -> dict:
    return _row(dim, n, method, res.dmax_db, res.peak_reduction_db, res.eta_vis,
                res.physics_evals, res.elapsed_s, seed, res.feasible, extra)


def _add_official(row: dict, bits) -> dict:
    """Add the official metrics (colleagues' simulator) to a 2D row, if available."""
    m = ob.official_metrics_2d(bits)
    if m is not None:
        row["Dmax_officiel_db"] = round(m["directivity_max_db"], 4)
        row["PeakRed_officiel_db"] = round(m["peak_reduction_db"], 4)
        row["eta_vis_officiel"] = round(m["eta_vis"], 4)
    return row


def _history_entry(dim: str, n: int, method: str, res: ExactOptResult) -> dict:
    return {"dimension": dim, "N": int(n), "method": method,
            "evals": list(map(int, res.history_evals)),
            "Dmax_db": list(map(float, res.history_dmax))}


# ---------------------------------------------------------------------------
# 1D benchmark (one size)
# ---------------------------------------------------------------------------
def _run_pair_1d(n: int, seed: int, pop: int, gens: int, refine_iters: int,
                 do_refine: bool, nn1_inf: int, base_dir: Optional[str]
                 ) -> Tuple[List[dict], List[dict]]:
    cfg = Config.create("1D", n, seed=seed)
    cfg = replace(cfg, opt=replace(cfg.opt, **GA_OVERRIDES))
    judge = ExactJudge1D(n)
    rows: List[dict] = []
    histories: List[dict] = []

    # Context rows (no GA budget): reproduced reference and stored NN1 code.
    m = judge.evaluate(rudin_shapiro_1d(n)[None, :])
    rows.append(_row_from_metrics("1D", n, REF_RS, {
        "directivity_max_db": float(m.dmax_db[0]),
        "peak_reduction_db": float(m.peak_reduction_db[0]),
        "eta_vis": float(m.eta_vis[0]),
    }, evals=1, elapsed=0.0, seed=seed, feasible=bool(m.eta_vis[0] >= judge.seuil_eta),
        extra={"bits": rudin_shapiro_1d(n).tolist()}))

    seqs = load_sequences(base=base_dir, n=n)
    if len(seqs.bits):
        j_best = int(np.argmin(seqs.dmax_officielle))
        mn = judge.evaluate(seqs.bits[j_best][None, :])
        rows.append(_row_from_metrics("1D", n, CTX_NN1_SEQ, {
            "directivity_max_db": float(mn.dmax_db[0]),
            "peak_reduction_db": float(mn.peak_reduction_db[0]),
            "eta_vis": float(mn.eta_vis[0]),
        }, evals=1, elapsed=0.0, seed=seed, feasible=bool(mn.eta_vis[0] >= judge.seuil_eta),
            extra={"Dmax_1D_officielle_binome": float(seqs.dmax_officielle[j_best]),
                   "indice_sequence": j_best, "bits": seqs.bits[j_best].tolist()}))

    # GA, random start.
    rng = np.random.default_rng(seed * 1000 + n)
    t0 = time.perf_counter()
    res_rand = genetic_algorithm_exact(cfg, judge, rng=rng, pop_size=pop, gens=gens,
                                       name=METHOD_RANDOM)
    res_rand.elapsed_s = time.perf_counter() - t0
    rows.append(_res_row("1D", n, METHOD_RANDOM, res_rand, seed,
                         extra={"best_bits": res_rand.best_bits.tolist()}))
    histories.append(_history_entry("1D", n, METHOD_RANDOM, res_rand))

    # GA, NN1 warm start: same RNG stream, same budget, only the seeds differ.
    # "GA depart NN1" = codes NN1 uniquement + aleatoires (aucune reference) :
    # mesure l'apport de l'IA seule. Les references vont dans "GA depart NN1 + refs".
    init, names = warmstart_population_1d(base=base_dir, n=n, pop=pop,
                                         nn1_codes=nn1_inf, seed=seed, include_refs=False)
    rng = np.random.default_rng(seed * 1000 + n + 1)
    t0 = time.perf_counter()
    res_nn1 = genetic_algorithm_exact(cfg, judge, rng=rng, init_population=init,
                                      init_names=names, pop_size=pop, gens=gens,
                                      name=METHOD_NN1)
    res_nn1.elapsed_s = time.perf_counter() - t0
    rows.append(_res_row("1D", n, METHOD_NN1, res_nn1, seed,
                         extra={"codes_initialisation": names,
                                "best_bits": res_nn1.best_bits.tolist()}))
    histories.append(_history_entry("1D", n, METHOD_NN1, res_nn1))

    # Codes MPS officiels 1D : lignes de reference + troisieme depart (NN1 + refs), meme budget.
    to_refine = [(res_rand, METHOD_RANDOM_REFINED), (res_nn1, METHOD_NN1_REFINED)]
    refs = _refs_1d(n)
    for ref_name, ref_bits in refs.items():
        mr = judge.evaluate(ref_bits[None, :])
        rows.append(_row_from_metrics("1D", n, ref_name, {
            "directivity_max_db": float(mr.dmax_db[0]),
            "peak_reduction_db": float(mr.peak_reduction_db[0]),
            "eta_vis": float(mr.eta_vis[0]),
        }, evals=1, elapsed=0.0, seed=seed, feasible=bool(mr.eta_vis[0] >= judge.seuil_eta),
            extra={"bits": ref_bits.tolist()}))
    if refs:
        init_r = init.copy()
        names_r = list(names)
        for k, (ref_name, ref_bits) in enumerate(refs.items()):
            slot = len(names) + k
            if slot >= pop:
                break
            init_r[slot] = ref_bits.astype(np.int8)
            names_r.append(ref_name)
        rng = np.random.default_rng(seed * 1000 + n + 1)
        t0 = time.perf_counter()
        res_refs = genetic_algorithm_exact(cfg, judge, rng=rng, init_population=init_r,
                                           init_names=names_r, pop_size=pop, gens=gens,
                                           name=METHOD_NN1_REFS)
        res_refs.elapsed_s = time.perf_counter() - t0
        rows.append(_res_row("1D", n, METHOD_NN1_REFS, res_refs, seed,
                             extra={"codes_initialisation": names_r,
                                    "best_bits": res_refs.best_bits.tolist()}))
        histories.append(_history_entry("1D", n, METHOD_NN1_REFS, res_refs))
        to_refine.append((res_refs, METHOD_NN1_REFS_REFINED))

    if do_refine:
        for res, method in to_refine:
            t0 = time.perf_counter()
            bits, metrics, evals = refine_1d(res.best_bits, judge, iterations=refine_iters,
                                            rng=np.random.default_rng(seed + 7))
            elapsed = time.perf_counter() - t0
            rows.append(_row_from_metrics(
                "1D", n, method, metrics, res.physics_evals + evals,
                res.elapsed_s + elapsed, seed,
                feasible=bool(metrics["eta_vis"] >= judge.seuil_eta),
                extra={"bits_inverses": metrics.get("bits_inverses"),
                       "best_bits": bits.tolist()}))
    return rows, histories


# ---------------------------------------------------------------------------
# 2D benchmark (one size)
# ---------------------------------------------------------------------------
def _run_pair_2d(n: int, seed: int, pop: int, gens: int, refine_iters: int,
                 refine_cand: int, do_refine: bool, base_dir: Optional[str]
                 ) -> Tuple[List[dict], List[dict]]:
    cfg = Config.create("2D", n, seed=seed)
    cfg = replace(cfg, opt=replace(cfg.opt, **GA_OVERRIDES))
    judge = ExactJudge2D(n, n)
    rows: List[dict] = []
    histories: List[dict] = []

    m = judge.evaluate(rudin_shapiro_2d(n, n)[None, :, :])
    rows.append(_add_official(_row_from_metrics("2D", n, REF_RS2D, {
        "directivity_max_db": float(m.dmax_db[0]),
        "peak_reduction_db": float(m.peak_reduction_db[0]),
        "eta_vis": float(m.eta_vis[0]),
    }, evals=1, elapsed=0.0, seed=seed, feasible=bool(m.eta_vis[0] >= judge.seuil_eta)),
        rudin_shapiro_2d(n, n)))

    # Official references (Golay 2D Luke, MPS) generated by the colleagues' package.
    for ref_name, ref_bits in _refs_2d(n).items():
        mr = judge.evaluate(ref_bits[None, :, :])
        rows.append(_add_official(_row_from_metrics("2D", n, ref_name, {
            "directivity_max_db": float(mr.dmax_db[0]),
            "peak_reduction_db": float(mr.peak_reduction_db[0]),
            "eta_vis": float(mr.eta_vis[0]),
        }, evals=1, elapsed=0.0, seed=seed, feasible=bool(mr.eta_vis[0] >= judge.seuil_eta)),
            ref_bits))

    mat = load_matrix(base=base_dir, n=n)
    rec = load_matrix_metrics(base=base_dir, n=n)
    mm = judge.evaluate(mat[None, :, :])
    rows.append(_add_official(_row_from_metrics("2D", n, CTX_BINOME_MAT, {
        "directivity_max_db": float(mm.dmax_db[0]),
        "peak_reduction_db": float(mm.peak_reduction_db[0]),
        "eta_vis": float(mm.eta_vis[0]),
    }, evals=1, elapsed=0.0, seed=seed, feasible=bool(mm.eta_vis[0] >= judge.seuil_eta),
        extra={"Dmax_2D_officielle_binome": rec.get("directivity_max_db"),
               "eta_vis_officielle_binome": rec.get("eta_vis")}), mat))

    rng = np.random.default_rng(seed * 1000 + 500 + n)
    t0 = time.perf_counter()
    res_rand = genetic_algorithm_exact(cfg, judge, rng=rng, pop_size=pop, gens=gens,
                                       name=METHOD_RANDOM)
    res_rand.elapsed_s = time.perf_counter() - t0
    rows.append(_add_official(_res_row("2D", n, METHOD_RANDOM, res_rand, seed,
                         extra={"best_bits": res_rand.best_bits.tolist()}), res_rand.best_bits))
    histories.append(_history_entry("2D", n, METHOD_RANDOM, res_rand))

    # "GA depart NN1" = codes IA uniquement + aleatoires (aucune reference).
    init, names = warmstart_population_2d(base=base_dir, n=n, pop=pop, seed=seed,
                                         include_refs=False)
    rng = np.random.default_rng(seed * 1000 + 500 + n + 1)
    t0 = time.perf_counter()
    res_nn1 = genetic_algorithm_exact(cfg, judge, rng=rng, init_population=init,
                                      init_names=names, pop_size=pop, gens=gens,
                                      name=METHOD_NN1)
    res_nn1.elapsed_s = time.perf_counter() - t0
    rows.append(_add_official(_res_row("2D", n, METHOD_NN1, res_nn1, seed,
                         extra={"codes_initialisation": names,
                                "best_bits": res_nn1.best_bits.tolist()}), res_nn1.best_bits))
    histories.append(_history_entry("2D", n, METHOD_NN1, res_nn1))

    # Troisieme depart : population NN1 + references officielles (Luke, MPS), meme budget.
    # Les references remplacent des individus aleatoires, juste apres les codes NN1.
    to_refine = [(res_rand, METHOD_RANDOM_REFINED), (res_nn1, METHOD_NN1_REFINED)]
    refs = _refs_2d(n)
    if refs:
        init_r = init.copy()
        names_r = list(names)
        for k, (ref_name, ref_bits) in enumerate(refs.items()):
            slot = len(names) + k
            if slot >= pop:
                break
            init_r[slot] = ref_bits.astype(np.int8)
            names_r.append(ref_name)
        rng = np.random.default_rng(seed * 1000 + 500 + n + 1)
        t0 = time.perf_counter()
        res_refs = genetic_algorithm_exact(cfg, judge, rng=rng, init_population=init_r,
                                           init_names=names_r, pop_size=pop, gens=gens,
                                           name=METHOD_NN1_REFS)
        res_refs.elapsed_s = time.perf_counter() - t0
        rows.append(_add_official(_res_row("2D", n, METHOD_NN1_REFS, res_refs, seed,
                             extra={"codes_initialisation": names_r,
                                    "best_bits": res_refs.best_bits.tolist()}), res_refs.best_bits))
        histories.append(_history_entry("2D", n, METHOD_NN1_REFS, res_refs))
        to_refine.append((res_refs, METHOD_NN1_REFS_REFINED))

    if do_refine:
        for res, method in to_refine:
            t0 = time.perf_counter()
            bits, metrics, evals = refine_2d(res.best_bits, judge, iterations=refine_iters,
                                            nb_candidates=refine_cand,
                                            rng=np.random.default_rng(seed + 13))
            elapsed = time.perf_counter() - t0
            rows.append(_add_official(_row_from_metrics(
                "2D", n, method, metrics, res.physics_evals + evals,
                res.elapsed_s + elapsed, seed,
                feasible=bool(metrics["eta_vis"] >= judge.seuil_eta),
                extra={"bits_inverses": metrics.get("bits_inverses"),
                       "best_bits": bits.tolist()}), bits))
    return rows, histories


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def judge_validation(base_dir: str) -> Dict[str, object]:
    """Cross-check locally reproducible recorded metrics, without requiring an official package."""
    checks: List[dict] = []
    for n in discover_sizes(base_dir):
        try:
            rec = load_matrix_metrics(base=base_dir, n=n)
            mat = load_matrix(base=base_dir, n=n)
            m = ExactJudge2D(n, n).evaluate(mat[None, :, :])
            checks.append({
                "source": f"matrice_2d_separable.json N={n}",
                "Dmax_db_error": abs(float(m.dmax_db[0]) - float(rec["directivity_max_db"])),
                "PeakRed_db_error": abs(float(m.peak_reduction_db[0]) - float(rec["peak_reduction_db"])),
                "eta_vis_error": abs(float(m.eta_vis[0]) - float(rec["eta_vis"])),
            })
        except Exception as exc:
            checks.append({"source": f"matrice_2d_separable N={n}", "error": str(exc)})
    try:
        B, cfg = load_refined_matrix(base_dir)
        c = cfg["configuration"]
        rec = cfg["meilleure"]["metriques"]
        m = ExactJudge2D(int(c["NX"]), int(c["NY"]),
                         dx_tilde=float(c["dx_sur_lambda"]),
                         dy_tilde=float(c["dy_sur_lambda"]),
                         theta_inc_deg=float(c["theta_inc_deg"]),
                         phi_inc_deg=float(c["phi_inc_deg"])).evaluate(B[None, :, :])
        checks.append({
            "source": "affinage_2d_meilleure N=100",
            "Dmax_db_error": abs(float(m.dmax_db[0]) - float(rec["directivity_max_db"])),
            "PeakRed_db_error": abs(float(m.peak_reduction_db[0]) - float(rec["peak_reduction_db"])),
            "eta_vis_error": abs(float(m.eta_vis[0]) - float(rec["eta_vis"])),
        })
    except Exception as exc:
        checks.append({"source": "affinage_2d_meilleure N=100", "error": str(exc)})
    numeric = [c for c in checks if "error" not in c]
    return {
        "judge_backend": "local_reimplementation",
        "official_package_available": False,
        "checks": checks,
        "max_error": {
            "Dmax_db": max((c["Dmax_db_error"] for c in numeric), default=None),
            "PeakRed_db": max((c["PeakRed_db_error"] for c in numeric), default=None),
            "eta_vis": max((c["eta_vis_error"] for c in numeric), default=None),
        },
    }


def run_comparison(
    base_dir: Optional[str] = None,
    sizes_1d: Optional[List[int]] = None,
    sizes_2d: Optional[List[int]] = None,
    pop_1d: int = 64,
    gens_1d: int = 60,
    pop_2d: int = 32,
    gens_2d: int = 25,
    refine_iters_1d: int = 60,
    refine_iters_2d: int = 120,
    refine_cand_2d: int = 32,
    seed: int = 42,
    do_2d: bool = True,
    do_refine: bool = True,
    nn1_inf: int = 8,
    out_dir: Optional[str] = None,
) -> Dict[str, object]:
    """Run the whole benchmark and write JSON / CSV / figures. Returns the payload."""
    base_dir = base_dir or partner_dir()
    out = Path(out_dir) if out_dir else OUT_DIR
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    sizes_1d = list(sizes_1d) if sizes_1d else [16, 32, 50, 64, 100, 128]
    sizes_2d = list(sizes_2d) if sizes_2d is not None else ([16, 32, 50, 64, 100, 128] if do_2d else [])

    rows: List[dict] = []
    histories: List[dict] = []
    for n in sizes_1d:
        r, h = _run_pair_1d(n, seed, pop_1d, gens_1d, refine_iters_1d,
                            do_refine, nn1_inf, base_dir)
        rows.extend(r)
        histories.extend(h)
        _print_progress("1D", n, r)
    for n in sizes_2d:
        r, h = _run_pair_2d(n, seed, pop_2d, gens_2d, refine_iters_2d,
                            refine_cand_2d, do_refine, base_dir)
        rows.extend(r)
        histories.extend(h)
        _print_progress("2D", n, r)

    payload = {
        "judge_backend": "local_reimplementation",
        "judge_validation": judge_validation(base_dir),
        "alignment": ALIGNMENT_NOTES,
        "official_backend_available": ob.AVAILABLE,
        "budget": {
            "seed": seed,
            "population_1D": pop_1d, "generations_1D": gens_1d,
            "population_2D": pop_2d, "generations_2D": gens_2d,
            "affinage_local": bool(do_refine),
            "iterations_affinage_1D": refine_iters_1d,
            "iterations_affinage_2D": refine_iters_2d,
            "candidats_affinage_2D": refine_cand_2d,
            "identiques_entre_methodes": True,
        },
        "partner_dir": base_dir,
        "results": rows,
        "histories": histories,
    }

    json_path = out / "comparison_ga_vs_nn1.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    csv_path = out / "comparison_ga_vs_nn1.csv"
    cols = ["dimension", "N", "method", "Dmax_db", "PeakRed_db", "eta_vis",
            "Dmax_officiel_db", "PeakRed_officiel_db", "eta_vis_officiel",
            "physics_evals", "elapsed_s", "feasible", "seed", "judge_backend"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    figures = _figures(payload, histories, fig_dir)
    payload["outputs"] = {"json": str(json_path), "csv": str(csv_path), "figures": figures}
    return payload


def _print_progress(dim: str, n: int, rows: List[dict]) -> None:
    for r in rows:
        if r["method"] in (METHOD_RANDOM, METHOD_NN1):
            print(f"[{dim} N={n}] {r['method']:<22} Dmax={r['Dmax_db']:6.2f} dB "
                  f"PeakRed={r['PeakRed_db']:6.2f} eta={r['eta_vis']:.3f} "
                  f"evals={r['physics_evals']} ({r['elapsed_s']} s)", flush=True)


# ---------------------------------------------------------------------------
# Figures (300 DPI)
# ---------------------------------------------------------------------------
def _figures(payload: Dict[str, object], histories: List[dict], fig_dir: Path) -> List[str]:
    written: List[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return written

    rows = payload["results"]

    # ---- Figure 1: Dmax convergence vs physics evaluations (1D and 2D) ----
    dims = [dim for dim in ("1D", "2D") if any(h.get("dimension") == dim for h in histories)]
    if dims:
        fig, dim_axes = plt.subplots(
            len(dims), 1,
            figsize=(12.5, 3.8 * len(dims)),
            squeeze=False,
        )
        for row_idx, dim in enumerate(dims):
            dim_hist = [h for h in histories if h.get("dimension") == dim]
            sizes = sorted({h["N"] for h in dim_hist})
            for n in sizes:
                ax = dim_axes[row_idx, 0]
                for h in [x for x in dim_hist if x["N"] == n]:
                    ax.plot(h["evals"], h["Dmax_db"], marker=".", ms=2.5, lw=1,
                            label=f"{h['method']} (N={n})")
            ax.set_title(f"{dim} : convergence Dmax")
            ax.set_xlabel("evaluations physiques")
            ax.set_ylabel("Dmax (dB)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        p = fig_dir / "convergence_ga_nn1.png"
        fig.savefig(p, dpi=300)
        plt.close(fig)
        written.append(str(p))

    # ---- Figure 2: final metrics vs size (both GA methods + context rows) ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
    for ax, dim in zip(axes, ("1D", "2D")):
        sub = [r for r in rows if r["dimension"] == dim]
        if not sub:
            ax.set_visible(False)
            continue
        methods = [m for m in (METHOD_RANDOM, METHOD_NN1, METHOD_RANDOM_REFINED,
                               METHOD_NN1_REFINED) if any(r["method"] == m for r in sub)]
        refs = [r["method"] for r in sub if r["method"] not in methods]
        for m in methods:
            pts = sorted((r["N"], r["Dmax_db"]) for r in sub if r["method"] == m)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=m)
        for m in refs:
            pts = sorted((r["N"], r["Dmax_db"]) for r in sub if r["method"] == m)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "s--", lw=1, label=m)
        ax.set_title(f"{dim} : Dmax finale (juge exact)")
        ax.set_xlabel("N")
        ax.set_ylabel("Dmax (dB)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    p = fig_dir / "final_metrics_ga_nn1.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    written.append(str(p))

    # ---- Figure 3: best 1D patterns of both GA methods + references ----
    if sizes:
        n = max(sizes)
        judge = ExactJudge1D(n)
        sub = [r for r in rows if r["dimension"] == "1D" and r["N"] == n]
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        theta = np.degrees(np.arcsin(np.clip(judge.u, -1.0, 1.0)))

        def plot_bits(label: str, bits) -> None:
            P = judge.power(np.asarray(bits, dtype=np.uint8)[None, :])[0]
            ax.plot(theta, 10.0 * np.log10(np.maximum(P, 1e-12)), lw=1.0, label=label)

        row_rs = next((r for r in sub if r["method"] == REF_RS), None)
        if row_rs is not None:
            plot_bits("Rudin-Shapiro (reproduite)", row_rs["extra"]["bits"])
        row_nn1 = next((r for r in sub if r["method"] == CTX_NN1_SEQ), None)
        if row_nn1 is not None:
            plot_bits("sequence NN1 stockee (binome)", row_nn1["extra"]["bits"])
        for m in (METHOD_RANDOM, METHOD_NN1, METHOD_RANDOM_REFINED, METHOD_NN1_REFINED):
            row = next((r for r in sub if r["method"] == m), None)
            if row is not None and "best_bits" in row["extra"]:
                plot_bits(m, row["extra"]["best_bits"])
        ax.set_xlabel("theta (degres)")
        ax.set_ylabel("P (dB, 0 = pic PEC)")
        ax.set_title(f"1D, N = {n} : diagrammes des codes retenus")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = fig_dir / "best_patterns_1d.png"
        fig.savefig(p, dpi=300)
        plt.close(fig)
        written.append(str(p))
    return written


def _print_summary(payload: Dict[str, object]) -> None:
    rows = payload["results"]
    print("\n=== Resume comparatif (juge exact : Dmax / PeakRed / eta_vis) ===")
    print(f"{'dim':<4} {'N':>4}  {'methode':<44} {'Dmax':>7} {'PeakRed':>8} {'eta':>6} "
          f"{'evals':>7} {'s':>7}")
    for r in rows:
        print(f"{r['dimension']:<4} {r['N']:>4}  {r['method']:<44} {r['Dmax_db']:7.2f} "
              f"{r['PeakRed_db']:8.2f} {r['eta_vis']:6.3f} {r['physics_evals']:>7} "
              f"{r['elapsed_s']:>7.1f}")


def _stats(values: List[float]) -> Dict[str, float]:
    a = np.asarray(values, dtype=float)
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=0)),
        "median": float(np.median(a)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def run_multiseed(
    seeds: List[int],
    base_dir: Optional[str],
    sizes_1d: List[int],
    sizes_2d: List[int],
    pop_1d: int,
    gens_1d: int,
    pop_2d: int,
    gens_2d: int,
    refine_iters_1d: int,
    refine_iters_2d: int,
    refine_cand_2d: int,
    do_2d: bool,
    do_refine: bool,
    nn1_inf: int,
    out_dir: Path,
) -> Dict[str, object]:
    base_dir = base_dir or partner_dir()
    temp_root = out_dir / ".multiseed_runs"
    temp_root.mkdir(parents=True, exist_ok=True)
    runs: List[dict] = []
    histories: List[dict] = []
    for seed in seeds:
        seed_dir = temp_root / f"seed_{seed}"
        payload = run_comparison(
            base_dir=base_dir, sizes_1d=sizes_1d, sizes_2d=sizes_2d,
            pop_1d=pop_1d, gens_1d=gens_1d, pop_2d=pop_2d, gens_2d=gens_2d,
            refine_iters_1d=refine_iters_1d, refine_iters_2d=refine_iters_2d,
            refine_cand_2d=refine_cand_2d, seed=seed, do_2d=do_2d,
            do_refine=do_refine, nn1_inf=nn1_inf, out_dir=str(seed_dir),
        )
        runs.extend({**r, "seed": seed} for r in payload["results"])
        histories.extend(payload["histories"])

    methods = (METHOD_RANDOM, METHOD_NN1, METHOD_RANDOM_REFINED, METHOD_NN1_REFINED)
    summary = []
    for dim in sorted({r["dimension"] for r in runs}):
        for n in sorted({r["N"] for r in runs if r["dimension"] == dim}):
            for method in methods:
                vals = [r for r in runs if r["dimension"] == dim and r["N"] == n and r["method"] == method]
                if not vals:
                    continue
                summary.append({
                    "dimension": dim, "N": n, "method": method,
                    "Dmax_db": _stats([r["Dmax_db"] for r in vals]),
                    "PeakRed_db": _stats([r["PeakRed_db"] for r in vals]),
                    "eta_vis": _stats([r["eta_vis"] for r in vals]),
                    "physics_evals": _stats([r["physics_evals"] for r in vals]),
                    "elapsed_s": _stats([r["elapsed_s"] for r in vals]),
                    "judge_backend": "local_reimplementation",
                    "seeds": seeds,
                })

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "comparison_ga_vs_nn1_multiseed.json"
    payload = {
        "judge_backend": "local_reimplementation",
        "judge_validation": judge_validation(base_dir),
        "alignment": ALIGNMENT_NOTES,
        "seeds": seeds,
        "budget": {
            "population_1D": pop_1d, "generations_1D": gens_1d,
            "population_2D": pop_2d, "generations_2D": gens_2d,
            "identiques_entre_methodes": True,
        },
        "summary": summary,
        "runs": runs,
        "histories": histories,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = out_dir / "comparison_ga_vs_nn1_multiseed.csv"
    cols = ["dimension", "N", "method", "Dmax_db_mean", "Dmax_db_std", "Dmax_db_median",
            "Dmax_db_min", "Dmax_db_max", "PeakRed_db_mean", "PeakRed_db_std",
            "eta_vis_mean", "eta_vis_std", "physics_evals_mean", "physics_evals_std",
            "elapsed_s_mean", "elapsed_s_std", "judge_backend"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in summary:
            w.writerow({
                "dimension": s["dimension"], "N": s["N"], "method": s["method"],
                "Dmax_db_mean": s["Dmax_db"]["mean"], "Dmax_db_std": s["Dmax_db"]["std"],
                "Dmax_db_median": s["Dmax_db"]["median"], "Dmax_db_min": s["Dmax_db"]["min"],
                "Dmax_db_max": s["Dmax_db"]["max"], "PeakRed_db_mean": s["PeakRed_db"]["mean"],
                "PeakRed_db_std": s["PeakRed_db"]["std"], "eta_vis_mean": s["eta_vis"]["mean"],
                "eta_vis_std": s["eta_vis"]["std"], "physics_evals_mean": s["physics_evals"]["mean"],
                "physics_evals_std": s["physics_evals"]["std"], "elapsed_s_mean": s["elapsed_s"]["mean"],
                "elapsed_s_std": s["elapsed_s"]["std"], "judge_backend": s["judge_backend"],
            })

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "multiseed_summary.png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), squeeze=False)
        for ax, dim in zip(axes[0], ("1D", "2D")):
            dh = [h for h in histories if h["dimension"] == dim]
            for method in (METHOD_RANDOM, METHOD_NN1):
                mh = [h for h in dh if h["method"] == method]
                if not mh:
                    continue
                lens = sorted({len(h["evals"]) for h in mh})
                if not lens:
                    continue
                L = lens[0]
                ev = np.asarray(mh[0]["evals"])
                vals = np.asarray([h["Dmax_db"] for h in mh if len(h["Dmax_db"]) == L])
                if vals.size == 0:
                    continue
                mean = vals.mean(axis=0)
                std = vals.std(axis=0)
                ax.plot(ev, mean, label=method)
                ax.fill_between(ev, mean - std, mean + std, alpha=0.2)
            ax.set_title(dim)
            ax.set_xlabel("evaluations physiques")
            ax.set_ylabel("Dmax moyen (dB)")
            ax.grid(alpha=0.3)
            handles, _ = ax.get_legend_handles_labels()
            if handles:
                ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_path, dpi=300)
        plt.close(fig)
    except ImportError:
        pass
    payload["outputs"] = {"json": str(json_path), "csv": str(csv_path), "figure": str(fig_path)}
    shutil.rmtree(temp_root, ignore_errors=True)
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--partner-dir", default=None, help="partner artifacts folder (read-only)")
    p.add_argument("--sizes", default="16,32,50,64,100,128", help="1D sizes (csv)")
    p.add_argument("--sizes-2d", default="16,32,50,64,100,128", help="2D sizes (csv)")
    p.add_argument("--pop-1d", type=int, default=64)
    p.add_argument("--gens-1d", type=int, default=60)
    p.add_argument("--pop-2d", type=int, default=32)
    p.add_argument("--gens-2d", type=int, default=25)
    p.add_argument("--refine-iters-1d", type=int, default=60)
    p.add_argument("--refine-iters-2d", type=int, default=120)
    p.add_argument("--refine-cand-2d", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", default=None, help="comma-separated seeds for multi-seed campaign")
    p.add_argument("--judge", choices=("local", "official"), default="local",
                   help="local reimplementation (default); official requires an available backend")
    p.add_argument("--skip-2d", action="store_true")
    p.add_argument("--skip-refine", action="store_true")
    p.add_argument("--quick", action="store_true", help="tiny smoke run on N=16 only")
    p.add_argument("--mutation-bits", type=int, default=0,
                   help="max bits inverses par enfant (0 = taux par bit d'origine)")
    p.add_argument("--crossover", choices=("uniform", "block"), default="uniform")
    p.add_argument("--n-elite", type=int, default=1)
    p.add_argument("--out-dir", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    GA_OVERRIDES.update(ga_mutation_bits=args.mutation_bits,
                        ga_crossover_mode=args.crossover, ga_n_elite=args.n_elite)
    if args.judge == "official":
        raise SystemExit("--judge official: no verified official backend is available in this environment")
    sizes_1d = [int(s) for s in args.sizes.split(",") if s.strip()]
    sizes_2d = [int(s) for s in args.sizes_2d.split(",") if s.strip()]
    pop1, gens1 = args.pop_1d, args.gens_1d
    pop2, gens2 = args.pop_2d, args.gens_2d
    r1, r2, c2 = args.refine_iters_1d, args.refine_iters_2d, args.refine_cand_2d
    nn1_inf = 8
    if args.quick:
        sizes_1d, sizes_2d = [16], []
        pop1, gens1, pop2, gens2 = 8, 3, 8, 2
        r1, r2, c2, nn1_inf = 5, 5, 8, 3
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        out = Path(args.out_dir) if args.out_dir else OUT_DIR
        payload = run_multiseed(
            seeds=seeds, base_dir=args.partner_dir, sizes_1d=sizes_1d,
            sizes_2d=sizes_2d if not (args.skip_2d or args.quick) else [],
            pop_1d=pop1, gens_1d=gens1, pop_2d=pop2, gens_2d=gens2,
            refine_iters_1d=r1, refine_iters_2d=r2, refine_cand_2d=c2,
            do_2d=not (args.skip_2d or args.quick), do_refine=not args.skip_refine,
            nn1_inf=nn1_inf, out_dir=out,
        )
        print("\nMulti-seed sorties :", payload["outputs"])
        return
    payload = run_comparison(
        base_dir=args.partner_dir,
        sizes_1d=sizes_1d,
        sizes_2d=sizes_2d if not (args.skip_2d or args.quick) else [],
        pop_1d=pop1, gens_1d=gens1, pop_2d=pop2, gens_2d=gens2,
        refine_iters_1d=r1, refine_iters_2d=r2, refine_cand_2d=c2,
        seed=args.seed, do_2d=not (args.skip_2d or args.quick),
        do_refine=not args.skip_refine, nn1_inf=nn1_inf, out_dir=args.out_dir,
    )
    _print_summary(payload)
    print("\nSorties :", payload["outputs"])


if __name__ == "__main__":
    main()
