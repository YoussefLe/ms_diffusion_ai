"""Figures de synthese pour la presentation (a partir de comparison_ga_vs_nn1.csv).

Usage :
    python figures_presentation.py mes_resultats_refs/comparison_ga_vs_nn1.csv

Produit, dans le dossier du CSV :
    fig1_comparaison_methodes.png : 4 methodes + meilleure reference, en fonction de N (1D et 2D)
    fig2_meilleur_code_par_N.png  : pour chaque N, le code le plus diffusant et qui l'a produit
En 2D, la Dmax du simulateur officiel est utilisee quand elle est disponible.
"""
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

# Methodes montrees sur la figure 1 : (libelle court, nom 1D, nom 2D, couleur)
METHODES = [
    ("NN1 seul (sans GA)", "NN1 sequence stockee (sans GA)",
     "Matrice IA separable du binome (sans GA)", "#f47230"),
    ("GA aleatoire + affinage", "GA aleatoire + affinage local",
     "GA aleatoire + affinage local", "#00b894"),
    ("GA depart NN1 + affinage", "GA NN1 + affinage local",
     "GA NN1 + affinage local", "#6a4ce2"),
    ("GA NN1 + refs + affinage (chaine complete)",
     "GA NN1 + refs officielles + affinage local",
     "GA NN1 + refs officielles + affinage local", "#257de0"),
]
GRIS = "#666666"
BORNE_GOLAY = 3.01  # dB


def dmax(df):
    """Dmax officielle si disponible (2D), sinon Dmax du juge local."""
    d = df["Dmax_db"].copy()
    if "Dmax_officiel_db" in df:
        off = pd.to_numeric(df["Dmax_officiel_db"], errors="coerce")
        d = off.where(off.notna(), d)
    return d


COURTS = {
    "NN1 sequence stockee (sans GA)": "NN1 seul",
    "Matrice IA separable du binome (sans GA)": "NN1 seul",
    "GA depart aleatoire": "GA aleatoire",
    "GA aleatoire + affinage local": "GA aleatoire + aff.",
    "GA depart NN1": "GA NN1",
    "GA NN1 + affinage local": "GA NN1 + aff.",
    "GA depart NN1 + refs officielles": "GA NN1 + refs",
    "GA NN1 + refs officielles + affinage local": "GA NN1 + refs + aff.",
}


def nom_court(method):
    if method in COURTS:
        return COURTS[method]
    m = method.replace(" (reproduite)", "").replace(" (officiel)", "")
    return m.replace("Reference ", "").replace(" separable", "").strip()


def main(path):
    df = pd.read_csv(path)
    df["D"] = dmax(df)
    out = os.path.dirname(os.path.abspath(path))
    dims = [d for d in ("1D", "2D") if d in set(df["dimension"])]

    # ---------- Figure 1 : comparaison des methodes ----------
    fig, axes = plt.subplots(1, len(dims), figsize=(6.5 * len(dims), 5.2), squeeze=False)
    for ax, dim in zip(axes[0], dims):
        sub = df[df["dimension"] == dim]
        ns = sorted(sub["N"].unique())
        x = range(len(ns))
        refs = sub[sub["method"].str.startswith("Reference")]
        best_ref = [refs[refs["N"] == n]["D"].min() for n in ns]
        # references : marqueurs seuls (ce ne sont pas les memes codes d'un N a l'autre)
        ax.plot(x, best_ref, color=GRIS, ls="none", marker="s", ms=14,
                mfc="none", mew=2, zorder=5,
                label="Meilleure reference a ce N (Golay/RS, Luke, MPS)")
        for label, m1, m2, col in METHODES:
            rows = sub[sub["method"] == (m1 if dim == "1D" else m2)].set_index("N")["D"]
            if rows.empty:
                continue
            y = [rows.get(n, float("nan")) for n in ns]
            ax.plot(x, y, color=col, lw=2, marker="o", ms=8, label=label)
        ax.axhline(BORNE_GOLAY, color=GRIS, lw=1, alpha=0.5)
        ax.text(len(ns) - 1.5, BORNE_GOLAY - 0.03, "borne Golay 3 dB", color=GRIS,
                fontsize=8, ha="center", va="top")
        ax.set_xticks(list(x), [str(n) for n in ns])
        ax.set_xlabel("N (taille du code)")
        ax.set_ylabel("Dmax (dB)  - plus bas = plus diffusant")
        ax.set_title(f"{dim} : Dmax finale par methode")
        ax.grid(axis="y", alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, l = axes[0][-1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    f1 = os.path.join(out, "fig1_comparaison_methodes.png")
    fig.savefig(f1, dpi=160)
    plt.close(fig)

    # ---------- Figure 2 : meilleur code par N ----------
    fig, axes = plt.subplots(1, len(dims), figsize=(6.5 * len(dims), 4.6), squeeze=False)
    for ax, dim in zip(axes[0], dims):
        sub = df[df["dimension"] == dim]
        ns = sorted(sub["N"].unique())
        for i, n in enumerate(ns):
            rn = sub[sub["N"] == n]
            # Egalite (a 0,001 dB pres) : on credite l'etape la plus simple qui atteint
            # ce niveau (reference > IA seule > GA ...), car les etapes suivantes
            # n'ont rien apporte.
            dmin = rn["D"].min()
            ties = rn[(rn["D"] - dmin).abs() < 1e-3]
            best = ties.iloc[0]   # ordre du CSV : references, IA seule, GA, affinage
            ref_ties = ties[ties["method"].str.startswith("Reference")]
            if not ref_ties.empty:
                best = ref_ties.iloc[0]
            # resultat de la chaine complete a ce N (losange), pour comparaison
            ch = rn[rn["method"] == "GA NN1 + refs officielles + affinage local"]["D"]
            if not ch.empty:
                ax.plot(i, ch.iloc[0], marker="D", color="#191919", ms=7, ls="none",
                        label="Chaine complete (NN1 + refs + GA + affinage)" if i == 0 else None)
            is_ref = best["method"].startswith("Reference")
            col = GRIS if is_ref else "#257de0"
            ax.bar(i, best["D"], color=col, width=0.6)
            ax.text(i, best["D"] * 1.04 + 0.05, f"{best['D']:.2f}", ha="center", fontsize=9)
            ax.text(i, 0.15, nom_court(best["method"]), rotation=90, ha="center",
                    va="bottom", fontsize=8, color="white")
        ax.axhline(BORNE_GOLAY, color=GRIS, lw=1, ls=":")
        ax.set_xticks(range(len(ns)), [str(n) for n in ns])
        ax.set_xlabel("N (taille du code)")
        ax.set_ylabel("Dmax du meilleur code (dB)")
        ax.set_title(f"{dim} : meilleur code a appliquer")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GRIS),
               plt.Rectangle((0, 0), 1, 1, color="#257de0"),
               plt.Line2D([], [], marker="D", color="#191919", ls="none", ms=7)]
    fig.legend(handles, ["Meilleur code = une reference",
                         "Meilleur code = produit par l'IA (seule ou + GA)",
                         "Resultat de la chaine complete a ce N"],
               loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    f2 = os.path.join(out, "fig2_meilleur_code_par_N.png")
    fig.savefig(f2, dpi=160)
    plt.close(fig)
    print("Ecrit :", f1, "\n       ", f2)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "comparison_ga_vs_nn1.csv")
