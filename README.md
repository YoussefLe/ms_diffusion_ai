# ms_diffusion_ai

Projet de recherche en Python pour la génération, l’apprentissage et l’optimisation de surfaces métasurfaces binaires 1D/2D. Le dépôt combine un pipeline principal de données, modèle de substitution et optimisations avec un banc de comparaison dédié entre un algorithme génétique à départ aléatoire et un algorithme génétique initialisé avec des codes NN1.

## Objectifs

- générer des réseaux binaires 1D ou des matrices binaires 2D ;
- entraîner des modèles de substitution CNN/MLP ;
- calculer des facteurs de réseau et des métriques physiques ;
- comparer plusieurs optimiseurs ;
- charger des artefacts NN1 issus d’un projet partenaire, lorsqu’ils sont disponibles ;
- comparer des GA à départ aléatoire ou NN1 sur des budgets identiques ;
- exporter des résultats reproductibles, des tableaux et des figures.

> Le dossier partenaire n’est pas inclus dans ce dépôt. Le loader recherche les artefacts à un emplacement local configurable et ne les copie ni ne les modifie.

## Structure

```text
ms_diffusion_ai/
├── main.py                    # Pipeline principal
├── compare_ga_nn1.py          # Comparaison GA aléatoire / GA NN1
├── config.py                  # Configuration centralisée et reproductibilité
├── dataset/                   # Génération et chargement des jeux de données
├── models/                    # Modèles CNN/MLP et entraînement
├── optimization/
│   ├── optimizers.py          # GA et optimisation assistée par modèle
│   ├── load_nn1.py            # Chargement des artefacts partenaires
│   └── local_refine.py        # Affinage local par inversion de bits
├── physics/
│   ├── array_factor.py        # Array factor et puissances du pipeline principal
│   ├── exact_judge.py         # Juge physique 1D/2D local
│   ├── benchmarks.py          # Codes/références du pipeline principal
│   └── reference_codes.py     # Références Rudin-Shapiro/Golay-RS
├── visualization/             # Génération des graphiques
├── tests/                     # Tests pytest
├── outputs/                   # Résultats, modèles, datasets et figures
├── pytest.ini                 # Configuration pytest
└── requirements.txt
```

## Installation

Python 3.10 ou supérieur est recommandé.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Sur Linux/macOS :

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Pipeline principal

Exemple 1D :

```bash
python main.py --mode 1D --size 16 --samples 10000 --model cnn --epochs 50 --seed 42
```

Exemple 2D :

```bash
python main.py --mode 2D --size 8 --samples 1500 --model cnn --epochs 50 --seed 42
```

Options utiles :

| Option | Description |
|---|---|
| `--mode {1D,2D}` | Géométrie du réseau |
| `--size N` | Taille 1D ou taille M=N en 2D |
| `--samples N` | Nombre d’échantillons du jeu de données |
| `--model {mlp,cnn}` | Architecture du modèle de substitution |
| `--epochs N` | Nombre d’époques |
| `--batch-size N` | Taille des lots |
| `--lr FLOAT` | Taux d’apprentissage |
| `--seed N` | Graine globale |
| `--ga-gens N` | Nombre de générations GA |
| `--sa-pool N` | Taille du pool d’optimisation assistée |
| `--sa-rounds N` | Nombre de tours d’assistance |

Le pipeline principal génère notamment les résultats dans `outputs/`, les jeux de données dans `outputs/data/`, les modèles dans `outputs/models/` et les graphiques dans `outputs/figures/`.

## Comparaison GA aléatoire / GA NN1

Le banc de comparaison utilise un juge physique commun. Il produit les métriques `Dmax`, `PeakRed` et `eta_vis`.

Exécution standard :

```bash
python compare_ga_nn1.py
```

Exécution rapide :

```bash
python compare_ga_nn1.py --quick
```

Exécution rapide multi-seeds :

```bash
python compare_ga_nn1.py --quick --seeds 0,1,2
```

Options principales :

| Option | Description |
|---|---|
| `--partner-dir CHEMIN` | Dossier partenaire en lecture seule |
| `--sizes 16,32,...` | Tailles 1D |
| `--sizes-2d 16,32,...` | Tailles 2D |
| `--pop-1d N` | Population 1D |
| `--gens-1d N` | Générations 1D |
| `--pop-2d N` | Population 2D |
| `--gens-2d N` | Générations 2D |
| `--seed N` | Graine mono-seed |
| `--seeds 0,1,2` | Campagne multi-seeds |
| `--judge local` | Juge local réimplémenté, valeur par défaut |
| `--judge official` | Backend officiel; rejeté si aucun backend vérifié n’est disponible |
| `--skip-2d` | Désactive les tailles 2D |
| `--skip-refine` | Désactive l’affinage local |
| `--quick` | Smoke test sur une configuration réduite |
| `--out-dir CHEMIN` | Répertoire de sortie |

### Backend physique

Le dépôt utilise par défaut `judge_backend: "local_reimplementation"`.

`metasurface_sim` ou un autre simulateur officiel équivalent n’est pas intégré comme backend vérifié dans l’environnement publié. Le juge local est une réimplémentation basée sur les scripts/formules documentés du projet partenaire. Les résultats locaux sont comparés aux métriques enregistrées disponibles, sans présenter ces écarts comme une validation d’un simulateur tiers absent.

L’option `--judge official` existe comme garde-fou mais nécessite un backend officiel installé et vérifié. Elle ne doit pas être utilisée avec une réimplémentation locale en prétendant qu’il s’agit du simulateur officiel.

### Métrologie

Les sorties regroupent :

- `Dmax` : directivité/dynamique maximale selon la définition du juge ;
- `eta_vis` : fraction de l’énergie dans le domaine visible ;
- `PeakRed` : réduction positive du pic par rapport à la surface PEC ;
- nombre d’évaluations physiques ;
- temps d’exécution ;
- graines ;
- historique de convergence.

Le juge pénalise les solutions dont `eta_vis` passe sous le seuil applicable afin d’éviter de privilégier les motifs qui rejettent l’énergie hors du domaine visible, notamment les configurations similaires à un damier.

## Alignement des artefacts partenaire

Les conventions locales sont :

- bits `{0,1}` ;
- bit `1` = déphasage 180° ;
- courants convertis selon `I = 1 - 2B` ;
- configuration locale standard 1D/2D documentée dans les scripts ;
- FFT 1D/2D et quadrature telles que configurées dans `physics/exact_judge.py`.

La matrice affinée partenaire `N=100` contient dans ses métadonnées :

- `dx/lambda = 0.45` ;
- `dy/lambda = 0.30` ;
- `theta_inc = 30°` ;
- `phi_inc = 0°` ;
- aucune fréquence enregistrée.

Dans le benchmark courant, cette matrice est utilisée uniquement comme code binaire de départ pour la configuration du juge `dx = dy = lambda/2`, incidence normale. Cela ne signifie pas que les configurations physiques d’origine et du benchmark sont identiques.

Les générateurs partenaires Lüke, MPS-MaxMF, MPS-Alt et Golay 2D Luke, lorsqu’aucun générateur vérifié n’est disponible, restent marqués `absent / non reproduit`. Rudin-Shapiro 1D et Golay-RS 2D séparable sont les références reproductibles documentées.

## Budgets et protocole d’équité

Pour une comparaison mono-seed standard :

- 1D : population `64`, générations `60`, soit `64 × (60 + 1) = 3904` évaluations physiques ;
- 2D : population `32`, générations `25`, soit `32 × (25 + 1) = 832` évaluations physiques ;
- départ aléatoire et départ NN1 utilisent les mêmes paramètres opérateurs, budget et graines ;
- seul le type d’initialisation varie ;
- l’affinage local est ajouté comme phase séparée et ses évaluations supplémentaires sont comptées dans les lignes correspondantes.

La campagne `--seeds` calcule moyenne, écart-type, médiane, minimum et maximum sur les graines demandées.

## Chargement des artefacts NN1

Le chemin du dossier partenaire peut être fourni :

```bash
python compare_ga_nn1.py --partner-dir "C:\chemin\vers\dossier_partenaire"
```

À défaut, `optimization/load_nn1.py` utilise `MS_PARTNER_DIR`, puis son chemin Windows par défaut. Le dossier partenaire reste en lecture seule.

Formats pris en charge ou inspectés selon les artefacts présents :

- `.pt` pour les états de modèles ;
- `.npz` pour les jeux de données/séquences ;
- `.npy` pour les matrices ;
- `.json` et `.txt` pour les métriques et métadonnées.

L’intégration doit échouer explicitement sur un format inattendu plutôt que d’inventer une conversion.

## Sorties

Sorties principales du banc GA/NN1 :

| Fichier | Contenu |
|---|---|
| `outputs/comparison_ga_vs_nn1.json` | Résultats mono-seed et historiques |
| `outputs/comparison_ga_vs_nn1.csv` | Tableau mono-seed |
| `outputs/comparison_ga_vs_nn1_multiseed.json` | Résultats statistiques multi-seeds |
| `outputs/comparison_ga_vs_nn1_multiseed.csv` | Statistiques multi-seeds |
| `outputs/SUMMARY_FOR_REPORT.md` | Synthèse factuelle pour le rapport |
| `outputs/figures/convergence_ga_nn1.png` | Convergence 1D/2D |
| `outputs/figures/final_metrics_ga_nn1.png` | Métriques finales |
| `outputs/figures/multiseed_summary.png` | Résumé multi-seeds |

Les figures du banc sont enregistrées à 300 DPI. Le dépôt peut contenir des datasets, modèles ou présentations produits par le pipeline principal.

## Tests

Exécuter toute la suite :

```bash
python -m pytest -q
```

Les tests couvrent notamment :

- chargement des artefacts NN1 ;
- conventions binaires ;
- formes des séquences/matrices ;
- métriques physiques ;
- alignement avec les métriques enregistrées ;
- budgets du GA ;
- raffinement local ;
- évaluation 2D par lots ;
- smoke test du script de comparaison.

## Reproductibilité

- les graines sont centralisées dans `Config.seed_everything` ;
- Python, NumPy et PyTorch sont initialisés lorsque les modules concernés sont exécutés ;
- les sorties doivent être interprétées avec leurs budgets, seeds et backend ;
- les compilations et environnements peuvent influencer les temps d’exécution ;
- une campagne multi-seeds est nécessaire pour tirer des conclusions statistiques robustes.

## Limites

- absence de backend officiel vérifié dans l’environnement publié ;
- absence de générateurs partenaires vérifiés pour certaines références ;
- fréquence non renseignée pour la matrice affinée `N=100` ;
- correspondance physique non garantie entre artefacts à paramètres différents ;
- la présence de fichiers générés dans `outputs/` ne garantit pas que tous les artefacts soient recalculables sans les données partenaires ;
- les résultats mono-seed ne constituent pas une preuve statistique.

## Licence

Ajoutez ici la licence souhaitée avant distribution publique (MIT, Apache-2.0, GPL, ou autre). À défaut d’une licence explicite, les droits ne sont pas accordés et le dépôt reste soumis aux règles par défaut du titulaire.
