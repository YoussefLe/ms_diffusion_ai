"""Generate a minimal 5-slide (white, black text) presentation of the project.

Run:  python make_slides.py
Output: outputs/ms_diffusion_ai_presentation.pptx
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

OUT = Path(__file__).resolve().parent / "outputs" / "ms_diffusion_ai_presentation.pptx"
FONT = "Calibri"
BLACK = RGBColor(0, 0, 0)


def add_slide(prs: Presentation, title: str, bullets: list[tuple[int, str]]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank layout

    # Title.
    box = slide.shapes.add_textbox(Inches(0.6), Inches(0.4), Inches(8.8), Inches(0.9))
    tf = box.text_frame
    tf.word_wrap = True
    run = tf.paragraphs[0].add_run()
    run.text = title
    run.font.size = Pt(28)
    run.font.bold = True
    run.font.name = FONT
    run.font.color.rgb = BLACK

    # Thin black separator line.
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.3), Inches(8.8), Pt(1)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = BLACK
    line.line.fill.background()

    # Bullets.
    box = slide.shapes.add_textbox(Inches(0.6), Inches(1.6), Inches(8.8), Inches(5.3))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for level, text in bullets:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = level
        run = p.add_run()
        run.text = ("- " + text) if level > 0 else text
        run.font.size = Pt(17) if level == 0 else Pt(14)
        run.font.name = FONT
        run.font.color.rgb = BLACK
        p.space_after = Pt(6)


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    add_slide(prs, "Optimizing the Diffusion of a 1-Bit Coded Metasurface Using AI", [
        (0, "Réduction du Radar Cross Section (RCS) par métasurface codée 1 bit"),
        (1, "Grille 1D (N = 16/32) ou 2D (8x8 / 16x16) de cellules binaires b ∈ {0, 1}"),
        (1, "Phase de réflexion φ ∈ {0, π} → coefficient e^jφ ∈ {+1, −1}"),
        (1, "Objectif : disperser l'onde incidente uniformément, atténuer le pic spéculaire"),
        (1, "Pipeline Python complet : physique, données, IA, optimisation, visualisation, tests"),
    ])

    add_slide(prs, "Simulateur physique (NumPy, 100 % vectorisé)", [
        (0, "Facteur de réseau réduit à un produit matriciel complexe S @ E"),
        (1, "1D : AF(θ) = Σ e^jπbn · e^jk·n·dx·sinθ, θ ∈ [−90°, 90°], 181 points"),
        (1, "2D : AF(θ, φ) sur 91 x 180 points (θ ∈ [0, 90°], φ ∈ [0, 360°[)"),
        (1, "f = 10 GHz, λ = 3 cm, pas d = λ/2 ; traitement par batch (B, N) / (B, M, N)"),
        (0, "Métriques : RCSR (dB) vs référence PEC + indice d'uniformité 1/(1+cv)"),
        (0, "Benchmarks analytiques : PEC, damier, Barker-13, Golay-8, dépointage"),
    ])

    add_slide(prs, "Architecture logicielle (Python 3.10+)", [
        (0, "config.py — dataclasses : hyperparamètres centralisés, seeds, CPU/CUDA"),
        (1, "physics/ — array_factor.py (simulateur) + benchmarks.py"),
        (1, "dataset/generate_data.py — motifs aléatoires / blocs / symétriques → .npz"),
        (0, "models/ — surrogate.py (MLP, CNN) + train.py (AdamW, early stopping)"),
        (0, "optimization/ — optimizers.py : GA exact vs optimisation assistée par IA"),
        (0, "visualization/ — figures 300 DPI ; tests/ — 11 tests pytest ; main.py (CLI)"),
        (1, "Reproductibilité : numpy / torch / random seedés ; zéro fuite de données"),
    ])

    add_slide(prs, "Modèles de substitution & optimisation", [
        (0, "SurrogateMLP : Linear + BatchNorm + GELU + Dropout, blocs résiduels"),
        (0, "SurrogateCNN : Conv1d / Conv2d résiduels (topologie spatiale), 3 sorties"),
        (1, "Prédiction simultanée : RCSR, uniformité, profil du diagramme de rayonnement"),
        (1, "Split 70/15/15 AVANT normalisation (zéro data leakage)"),
        (0, "Stratégie 1 — GA classique évalué par le simulateur exact"),
        (0, "Stratégie 2 — ~28 000 candidats scorés par le réseau, puis re-validation"),
        (1, "physique exacte du top-64 : résultat final garanti physiquement exact"),
    ])

    add_slide(prs, "Résultats & validation", [
        (0, "pytest : 11/11 tests passent (pic PEC = (MN)², symétries, dimensions, e2e)"),
        (0, "1D (N=16, 3000 échantillons, CNN, 20 epochs) : R² = 0.88 (RCSR)"),
        (1, "GA : −9.4 dB ; surrogate-assisté : −9.2 dB avec 64 évals physiques vs 1984"),
        (0, "2D 16x16 : surrogate-assisté atteint −24.2 dB (optimum damier analytique)"),
        (1, "GA seul : −17.7 dB — l'IA paie sur un espace de 2^256 configurations"),
        (0, "Livrables : figures 300 DPI, dataset .npz, best_model.pt, results.json"),
        (1, "CLI : python main.py --mode 2D --size 16 --samples 15000 --model cnn"),
    ])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"saved: {OUT}")


if __name__ == "__main__":
    main()
