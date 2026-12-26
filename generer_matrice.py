"""
Production de LA matrice de codage la plus diffusante pour une configuration donnee.

    parametres physiques (N, dx, dy, theta, phi)
      -> population de depart : codes NN1 + references officielles + aleatoires
      -> algorithme genetique (juge exact regle sur CETTE configuration)
      -> affinage local
      -> on repete pour plusieurs graines, on garde la meilleure matrice
      -> affinage_2d_meilleure.npy + affinage_2d_resultat.json (format lu par verifier_matrice.py)

Exemples :
    python generer_matrice.py --n 100 --dx 0.45 --dy 0.30 --theta 30 --phi 0
    python generer_matrice.py --n 64 --pas-mm 5 --freq-ghz 30 --seeds 0,1,2,3,4
    python generer_matrice.py --n 50 --codes-en-plus sequence_codage.npy   # code(s) en plus

La frequence n'intervient qu'a travers dx/lambda : avec --pas-mm et --freq-ghz,
dx/lambda = pas / (c / f). Matrices carrees N x N uniquement.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from config import Config
from optimization.load_nn1 import warmstart_population_2d
from optimization.local_refine import refine_2d
from optimization.optimizers import genetic_algorithm_exact
from physics.exact_judge import ExactJudge2D
from physics import official_backend as ob

C_MM_GHZ = 299.792458  # vitesse de la lumiere en mm.GHz : lambda (mm) = 299.79 / f (GHz)


def pas_en_lambda(args) -> Tuple[float, float]:
    """dx/lambda et dy/lambda, a partir de --dx/--dy ou de --pas-mm/--freq-ghz."""
    if args.pas_mm is not None or args.freq_ghz is not None:
        if args.pas_mm is None or args.freq_ghz is None:
            raise SystemExit("--pas-mm et --freq-ghz vont ensemble")
        lam = C_MM_GHZ / args.freq_ghz
        dx = args.pas_mm / lam
        dy = (args.pas_mm_y if args.pas_mm_y is not None else args.pas_mm) / lam
        return dx, dy
    return args.dx, (args.dy if args.dy is not None else args.dx)


def population_depart(n: int, pop: int, seed: int, partner_dir, codes_en_plus: List[np.ndarray]
                      ) -> Tuple[np.ndarray, List[str]]:
    """Codes NN1 (si disponibles pour ce N) + references officielles + codes en plus + aleatoires."""
    rng = np.random.default_rng(seed)
    population = rng.integers(0, 2, size=(pop, n, n)).astype(np.int8)
    noms: List[str] = []
    graines: List[np.ndarray] = []
    try:
        init, names = warmstart_population_2d(base=partner_dir, n=n, pop=pop, seed=seed,
                                              include_refs=False)
        for i, nm in enumerate(names):
            graines.append(init[i].astype(np.uint8))
            noms.append(nm)
    except Exception as e:  # pas de resultats NN1 du binome pour ce N
        print(f"  (pas de codes NN1 pour N = {n} : {type(e).__name__} ; on continue sans)")
    for nm, b in ob.official_references_2d(n).items():
        graines.append(b.astype(np.uint8))
        noms.append(nm)
    for k, b in enumerate(codes_en_plus):
        graines.append(b.astype(np.uint8))
        noms.append(f"Code en plus {k}")
    vus, k = set(), 0
    noms_gardes: List[str] = []
    for b, nm in zip(graines, noms):
        cle = b.tobytes()
        if cle in vus or k >= pop:
            continue
        vus.add(cle)
        population[k] = b.astype(np.int8)
        noms_gardes.append(nm)
        k += 1
    return population, noms_gardes


def charger_codes_en_plus(fichiers: List[str], n: int) -> List[np.ndarray]:
    """Fichiers .npy : matrice N x N, ou sequence de N bits (on en fait le produit exterieur)."""
    out = []
    for f in fichiers:
        b = np.asarray(np.load(f, allow_pickle=False)).astype(np.uint8)
        if b.ndim == 1 and b.size == n:
            b = (b[:, None] ^ b[None, :]).astype(np.uint8)  # produit exterieur : I = I1 I2^T
        if b.shape != (n, n) or not np.all((b == 0) | (b == 1)):
            raise SystemExit(f"{f} : il faut {n} bits ou une matrice {n} x {n} de 0/1")
        out.append(b)
    return out


def metriques_officielles(bits, dx, dy, ti, pi_) -> Dict[str, float]:
    m = ob.official_metrics_2d(bits, dx=dx, dy=dy, theta_inc_deg=ti, phi_inc_deg=pi_)
    if m is None:
        raise SystemExit("metasurface_sim (simulateur officiel) introuvable : il est necessaire ici")
    return m


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, required=True, help="taille N (matrice N x N)")
    p.add_argument("--dx", type=float, default=0.5, help="pas en x, en longueurs d'onde")
    p.add_argument("--dy", type=float, default=None, help="pas en y, en longueurs d'onde (defaut = dx)")
    p.add_argument("--pas-mm", type=float, default=None, help="pas en mm (avec --freq-ghz)")
    p.add_argument("--pas-mm-y", type=float, default=None, help="pas en y en mm (defaut = --pas-mm)")
    p.add_argument("--freq-ghz", type=float, default=None, help="frequence en GHz (avec --pas-mm)")
    p.add_argument("--theta", type=float, default=0.0, help="angle d'incidence theta (deg)")
    p.add_argument("--phi", type=float, default=0.0, help="angle d'incidence phi (deg)")
    p.add_argument("--seeds", default="0,1,2", help="graines, separees par des virgules")
    p.add_argument("--pop", type=int, default=32)
    p.add_argument("--gens", type=int, default=100)
    p.add_argument("--mutation-bits", type=int, default=5)
    p.add_argument("--crossover", choices=("uniform", "block"), default="block")
    p.add_argument("--n-elite", type=int, default=4)
    p.add_argument("--refine-iters", type=int, default=120)
    p.add_argument("--refine-cand", type=int, default=32)
    p.add_argument("--partner-dir", default=None, help="dossier des resultats NN1 du binome")
    p.add_argument("--codes-en-plus", nargs="*", default=[], help="fichiers .npy a ajouter au depart")
    p.add_argument("--out-dir", default="matrice_finale")
    args = p.parse_args()

    n = args.n
    dx, dy = pas_en_lambda(args)
    ti, pi_ = args.theta, args.phi
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Configuration : {n} x {n}, dx = {dx:.4f} lambda, dy = {dy:.4f} lambda, "
          f"theta = {ti} deg, phi = {pi_} deg ; graines {seeds}")

    judge = ExactJudge2D(n, n, dx_tilde=dx, dy_tilde=dy, theta_inc_deg=ti, phi_inc_deg=pi_)
    print(f"Seuil eta_vis pour ce pas : {judge.seuil_eta:.3f}")
    codes_en_plus = charger_codes_en_plus(args.codes_en_plus, n)

    candidats = []  # (score, nom, bits)
    # Les codes de depart eux-memes, evalues a CETTE configuration (pour comparaison).
    pop0, noms0 = population_depart(n, args.pop, seeds[0], args.partner_dir, codes_en_plus)
    print(f"Codes de depart ({len(noms0)} nommes, {args.pop - len(noms0)} aleatoires) :")
    for i, nm in enumerate(noms0):
        b = pop0[i].astype(np.uint8)
        s = float(judge.score(b[None])[0])
        print(f"   {nm:<55} Dmax = {s:6.2f} dB")
        candidats.append((s, f"Depart : {nm}", b))

    for seed in seeds:
        t0 = time.perf_counter()
        cfg = Config.create("2D", n, seed=seed)
        cfg = replace(cfg, opt=replace(cfg.opt, ga_mutation_bits=args.mutation_bits,
                                       ga_crossover_mode=args.crossover, ga_n_elite=args.n_elite))
        init, noms = population_depart(n, args.pop, seed, args.partner_dir, codes_en_plus)
        res = genetic_algorithm_exact(cfg, judge, rng=np.random.default_rng(seed * 1000 + n),
                                      init_population=init, init_names=noms,
                                      pop_size=args.pop, gens=args.gens, name="GA NN1 + refs")
        s_ga = float(judge.score(res.best_bits[None].astype(np.uint8))[0])
        candidats.append((s_ga, f"GA NN1 + refs (graine {seed})", res.best_bits.astype(np.uint8)))
        bits, met, _ = refine_2d(res.best_bits, judge, iterations=args.refine_iters,
                                 nb_candidates=args.refine_cand,
                                 rng=np.random.default_rng(seed + 13))
        s_aff = float(judge.score(np.asarray(bits, dtype=np.uint8)[None])[0])
        candidats.append((s_aff, f"GA NN1 + refs + affinage (graine {seed})",
                          np.asarray(bits, dtype=np.uint8)))
        print(f"Graine {seed} : GA {s_ga:6.2f} dB -> affinage {s_aff:6.2f} dB "
              f"({time.perf_counter() - t0:.0f} s)")

    candidats.sort(key=lambda c: c[0])
    s_best, nom_best, B = candidats[0]
    off = metriques_officielles(B, dx, dy, ti, pi_)
    faisable = off["eta_vis"] >= judge.seuil_eta
    print(f"\nMeilleure matrice : {nom_best}")
    print(f"   juge local : {s_best:.3f} dB ; simulateur officiel : Dmax = {off['directivity_max_db']:.3f} dB, "
          f"PeakRed = {off['peak_reduction_db']:.2f} dB, eta_vis = {off['eta_vis']:.3f} "
          f"({'OK' if faisable else 'SOUS LE SEUIL'})")

    np.save(out / "affinage_2d_meilleure.npy", B.astype(np.uint8))
    # Meme matrice en CSV (lignes = axe y / pas dy, colonnes = axe x / pas dx ; 1 = 180 deg)
    np.savetxt(out / "affinage_2d_meilleure.csv", B.astype(np.uint8), fmt="%d", delimiter=",")
    resultat = {
        "configuration": {"NX": n, "NY": n, "dx_sur_lambda": dx, "dy_sur_lambda": dy,
                          "theta_inc_deg": ti, "phi_inc_deg": pi_,
                          "pas_mm": args.pas_mm, "freq_ghz": args.freq_ghz},
        "meilleure": {"code": nom_best, "etat": "generer_matrice.py",
                      "metriques": off, "seuil_eta_vis": judge.seuil_eta},
        "reglages": {"graines": seeds, "pop": args.pop, "gens": args.gens,
                     "mutation_bits": args.mutation_bits, "crossover": args.crossover,
                     "n_elite": args.n_elite, "refine_iters": args.refine_iters,
                     "refine_cand": args.refine_cand, "codes_en_plus": args.codes_en_plus},
        "classement_juge_local": [{"code": nm, "Dmax_db": round(s, 4)} for s, nm, _ in candidats],
    }
    with open(out / "affinage_2d_resultat.json", "w") as f:
        json.dump(resultat, f, indent=2, ensure_ascii=False)
    print(f"\nEcrit : {out / 'affinage_2d_meilleure.npy'} et {out / 'affinage_2d_resultat.json'}")
    print(f"Verification : python verifier_matrice.py {out}")


if __name__ == "__main__":
    main()
