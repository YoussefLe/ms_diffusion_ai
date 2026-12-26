# ms_diffusion_ai

Projet de recherche en Python pour la génération, l'apprentissage et l'optimisation de métasurfaces binaires 1D/2D. Son but final est de produire **la matrice de codage la plus diffusante possible pour une configuration physique donnée** (taille N, pas, angle d'incidence...).

Le dépôt réunit trois choses :

- un **pipeline principal** : données, modèle de substitution, optimisations (`main.py`) ;
- un **banc de comparaison** équitable entre plusieurs façons de démarrer un algorithme génétique : départ aléatoire, départ NN1, départ NN1 + références (`compare_ga_nn1.py`) ;
- une **chaîne de production** qui génère puis vérifie la meilleure matrice (2D) ou la meilleure séquence (1D) pour une configuration choisie (`generer_matrice.py` et `verifier_matrice.py`).

Ce README décrit l'état de la branche `corrections-ga`. La section [Modifications apportées sur la branche `corrections-ga`](#modifications-apportées-sur-la-branche-corrections-ga) liste tout ce qui a changé par rapport à la version d'origine du dépôt, et pourquoi.

---

## Sommaire

1. [Principe de la chaîne](#principe-de-la-chaîne)
2. [Structure du dépôt](#structure)
3. [Installation](#installation)
4. [Simulateur officiel (metasurface_sim)](#simulateur-officiel-metasurface_sim)
5. [Résultats NN1 (Tâche 2)](#dossier-partenaire-artefacts-nn1)
6. [Conventions physiques](#conventions-physiques)
7. [Comparaison des méthodes : `compare_ga_nn1.py`](#comparaison-des-méthodes--compare_ga_nn1py)
8. [Figures de synthèse : `figures_presentation.py`](#figures-de-synthèse--figures_presentationpy)
9. [Production d'une matrice ou d'une séquence : `generer_matrice.py`](#production--generer_matricepy)
10. [Vérification indépendante : `verifier_matrice.py`](#vérification-indépendante--verifier_matricepy)
11. [Codes de référence](#codes-de-référence)
12. [Pipeline principal : `main.py`](#pipeline-principal--mainpy)
13. [Modifications apportées sur la branche `corrections-ga`](#modifications-apportées-sur-la-branche-corrections-ga)
14. [Reproduire tous les résultats, de A à Z](#reproduire-tous-les-résultats-de-a-à-z)
15. [Résultats obtenus](#résultats-obtenus)
16. [Git : commandes utiles](#git--commandes-utiles)
17. [Tests](#tests)
18. [Limites connues](#limites-connues)

---

## Principe de la chaîne

```
Paramètres physiques (N, dx/λ, dy/λ, θ, φ ; ou pas en mm + fréquence)
        │
        ├── Codes NN1 (points de départ appris, λ/2, incidence normale)
        ├── Références (simulateur officiel + Golay exacts de Turyn)
        └── Quelques individus aléatoires (diversité)
        │
        ▼
Algorithme génétique  ◄── Juge exact (Dmax + eta_vis), réglé sur CETTE configuration
        │
        ▼
Affinage local (inversion de bits)
        │
        ▼
Plusieurs graines → on garde la meilleure
        │
        ▼
Vérification (simulateur officiel + calcul indépendant)
        │
        ▼
Matrice / séquence la plus diffusante (.npy + .csv + .json)
```

- **NN1** fournit des codes de départ. Il a été entraîné à λ/2 en incidence normale. Il ne connaît pas les autres configurations.
- **Le juge exact** calcule le diagramme pour la configuration demandée, quels que soient le pas et l'angle.
- **Le GA et l'affinage** gardent les codes que le juge trouve les meilleurs. C'est donc eux qui **adaptent** la matrice à la configuration réelle.

---

## Structure

```
ms_diffusion_ai/
├── main.py                    # Pipeline principal (inchangé)
├── compare_ga_nn1.py          # Banc de comparaison GA aléatoire / NN1 / NN1 + références   [modifié]
├── generer_matrice.py         # Production de la meilleure matrice 2D ou séquence 1D          [nouveau]
├── verifier_matrice.py        # Vérification indépendante (2D et 1D)                          [nouveau]
├── figures_presentation.py    # Figures de synthèse à partir du CSV de comparaison            [nouveau]
├── config.py                  # Configuration centralisée et reproductibilité                 [modifié]
├── dataset/                   # Génération et chargement des jeux de données
├── models/                    # Modèles CNN/MLP et entraînement
├── optimization/
│   ├── optimizers.py          # GA et optimisation assistée par modèle                        [modifié]
│   ├── load_nn1.py            # Chargement des artefacts partenaires                          [modifié]
│   └── local_refine.py        # Affinage local par inversion de bits                          [modifié]
├── physics/
│   ├── array_factor.py        # Array factor et puissances du pipeline principal
│   ├── exact_judge.py         # Juge physique 1D/2D local                                     [modifié]
│   ├── official_backend.py    # Accès au simulateur officiel metasurface_sim                  [nouveau]
│   ├── golay_1d.py            # Codes de Golay exacts 1D, 2D séparables et non séparables     [nouveau]
│   ├── benchmarks.py          # Codes/références du pipeline principal
│   └── reference_codes.py     # Références Rudin-Shapiro / Golay-RS reproduites
├── visualization/             # Génération des graphiques
├── tests/                     # Tests pytest
├── outputs/                   # Résultats par défaut (si --out-dir n'est pas donné)
├── pytest.ini
└── requirements.txt
```

Malgré son nom, `physics/golay_1d.py` contient **aussi** les constructions 2D. Elles réutilisent la paire 1D.

---

## Installation

Python 3.10 ou supérieur est recommandé.

**Linux / macOS :**
```bash
cd ~chemin_dossier
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pandas          # nécessaire pour figures_presentation.py
```

**Windows :**
```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pandas
```

Le venv peut aussi être un venv existant qui contient déjà `torch` et `metasurface_sim`. C'est le cas sur le poste de développement : `.../code source/projet_ia_tandem/.venv`. Il suffit de l'activer avant de lancer les commandes .



**VS Code** (facultatif) : fichier `.vscode/settings.json` (ignoré par git).
```json
{
  "python.defaultInterpreterPath": ".../projet_ia_tandem/.venv/bin/python",
  "python.terminal.activateEnvironment": true,
  "terminal.integrated.env.linux": {
    "MS_PARTNER_DIR": ".../tache 2 reseau separable"
  },
  "python.testing.pytestEnabled": true,
  "python.testing.pytestArgs": ["-q"]
}
```
Après une modification de ce fichier, ouvre un **nouveau terminal** dans VS Code pour que les variables soient prises en compte.

---

## Simulateur officiel (metasurface_sim)

`metasurface_sim` est le simulateur de l'équipe Tâche 1. **Il n'est pas encore inclus dans ce dépôt**

Il est nécessaire pour :

- les colonnes `Dmax_officiel_db`, `PeakRed_officiel_db` et `eta_vis_officiel` du banc de comparaison (2D) ;
- les références officielles : Lüke, MPS-MaxMF, MPS-Alt, Golay-RS, Rudin-Shapiro ;
- `generer_matrice.py`, qui enregistre les métriques officielles de la matrice finale ;
- `verifier_matrice.py`.

Pour le rendre disponible, deux possibilités :

1. Il est **déjà installé** dans le venv : rien à faire.
2. Ses sources sont dans un dossier : ajoute ce dossier au chemin Python.
   ```bash
   export PYTHONPATH="/chemin/vers/le/dossier/src:$PYTHONPATH"
   export METASURFACE_SIM_SRC="/chemin/vers/le/dossier/src"     # utilisé par verifier_matrice.py
   ```

Pour vérifier qu'il est trouvé :
```bash
python -c "from physics import official_backend as ob; print('simulateur officiel disponible :', ob.AVAILABLE)"
```

Sans le simulateur, `compare_ga_nn1.py` tourne quand même : les colonnes « officiel » restent vides et les références officielles sont absentes. En revanche, `generer_matrice.py` et `verifier_matrice.py` s'arrêtent avec un message d'erreur.

---

## Résultats NN1 (Tâche 2)

Les codes NN1 (séquences, matrice IA séparable, matrice affinée 100×100) viennent du dossier de résultats de la partie tandem de la tâche 2. Ce dossier **n'est pas encore inclus dans le dépôt**. Il est lu en lecture seule, sans copie ni modification.

Le script cherche le dossier dans cet ordre :

1. l'option `--partner-dir` ;
2. la variable d'environnement `MS_PARTNER_DIR` ;
3. un chemin Windows par défaut, codé dans `optimization/load_nn1.py`. Il ne fonctionne pas sous Linux.

**Linux :**
```bash
export MS_PARTNER_DIR=".../tache 2 reseau separable"
```
ou, à chaque commande :
```bash
python compare_ga_nn1.py --partner-dir ".../tache 2 reseau separable"
```

Le dossier contient un sous-dossier par taille (`resultats_N16`, `resultats_N50`, …). Pour une taille absente :

- generer `resultats_NX` a partir de "tache 2 reseau separable" ou alors:
- `generer_matrice.py` continue **sans** codes NN1 (seulement références et aléatoires) et le signale ;
- `compare_ga_nn1.py` s'arrête, car il compare explicitement les départs NN1.

---

## Conventions physiques

- bits {0, 1} ; **bit 1 = déphasage 180°** ; courants **I = 1 − 2B** ;
- matrice 2D : **lignes = axe y (pas dy, indice m), colonnes = axe x (pas dx, indice n)**, forme `(NY, NX)`. Il ne faut **jamais transposer** une matrice quand dx ≠ dy ;
- facteur de réseau 2D :
  `AF(u, v) = Σ_{m,n} I[m, n] · exp( j 2π [ (dx/λ) n (u − u_s) + (dy/λ) m (v − v_s) ] )`
  avec `u = sin θ cos φ`, `v = sin θ sin φ`, `u_s = sin θ_inc cos φ_inc`, `v_s = sin θ_inc sin φ_inc` ;
- facteur de réseau 1D : `AF(u) = Σ_n I_n · exp( j 2π (dx/λ) n (u − u_s) )`, avec `u = sin θ` ;
- la fréquence et le pas n'interviennent **qu'à travers dx/λ**. Avec un pas en mm et une fréquence en GHz : `λ (mm) = 299,792458 / f (GHz)`, puis `dx/λ = pas / λ`.

**Métriques :**

| Métrique | Définition | Plus… |
|---|---|---|
| `Dmax` (dB) | pic du diagramme dans la zone visible / moyenne. En 2D : moyenne sur l'hémisphère pondérée par l'angle solide. En 1D : moyenne trapézoïdale en u | **bas** = plus diffusant |
| `PeakRed` (dB) | réduction du pic par rapport à une plaque métallique (PEC) de même taille | **haut** = mieux |
| `eta_vis` | part de l'énergie du spectre qui tombe dans la zone visible | doit dépasser le seuil |

**Seuil d'eta_vis adapté au pas :** `seuil = 0,60 / (U_x · U_y)` avec `U_x = max(1, 1 / (2 dx/λ))`, idem pour y. À λ/2, le seuil vaut 0,60. À un pas plus petit, une partie du spectre sort forcément de la zone visible, et le seuil baisse en conséquence. Un code sous le seuil est fortement pénalisé : +100 dB par unité manquante. Cela évite les motifs de type damier, qui envoient l'énergie hors de la zone visible.

**Ordres de grandeur utiles :**

- en 1D à λ/2, `eta_vis = 1` pour tout code : la zone visible couvre exactement une période du spectre ;
- un code de Golay garantit `Dmax ≤ 3,01 dB` (1D, et 2D non séparable) ;
- un produit séparable de deux Golay donne environ 6 dB (3 dB par axe).

---

## Comparaison des méthodes : `compare_ga_nn1.py`

Ce script compare, **à budget égal** (même population, même nombre de générations, mêmes opérateurs), trois façons de démarrer le GA, en 1D et en 2D, pour plusieurs tailles. Chaque GA est suivi d'un affinage local.

### Les méthodes (colonne `method` du CSV)

| Nom dans le CSV | Population de départ | Ce que la ligne mesure |
|---|---|---|
| `Reference …` | – (code fixe) | le niveau des codes classiques |
| `NN1 sequence stockee (sans GA)` (1D) / `Matrice IA separable du binome (sans GA)` (2D) | – | NN1 seul, sans optimisation |
| `GA depart aleatoire` | 100 % aléatoire | ce que le GA trouve seul |
| `GA depart NN1` | **codes NN1 uniquement** + aléatoires (aucune référence) | **l'apport de l'IA seule** |
| `GA depart NN1 + refs officielles` | codes NN1 + **toutes les références** + aléatoires | **l'apport de la chaîne complète** |
| `… + affinage local` | le meilleur code du GA correspondant, affiné | l'apport de l'affinage |

Les « refs officielles » de la troisième méthode comprennent les références du simulateur officiel **et** les Golay exacts de Turyn (voir [Codes de référence](#codes-de-référence)). Le nom n'a pas été changé, pour rester comparable avec les anciens CSV.

Codes NN1 de départ :

- **1D** : séquences NN1 stockées et inférences NN1 ;
- **2D** : matrice IA séparable, produits extérieurs de séquences NN1, et à N = 100 la matrice affinée 100×100 .

### Commandes

**Commande recommandée** (réglages du GA corrigé, toutes les tailles) :
```bash
python compare_ga_nn1.py --gens-2d 100 --mutation-bits 5 --crossover block --n-elite 4 --out-dir mes_resultats_golay
```

**Essai rapide** (N = 16 seulement) :
```bash
python compare_ga_nn1.py --quick --out-dir essai_quick
```

**Seulement certaines tailles :**
```bash
python compare_ga_nn1.py --sizes 50,64 --sizes-2d 50 --gens-2d 100 --mutation-bits 5 --crossover block --n-elite 4 --out-dir mes_resultats_50_64
```

**1D seulement** (rapide) :
```bash
python compare_ga_nn1.py --skip-2d --mutation-bits 5 --crossover block --n-elite 4 --out-dir mes_resultats_1d
```

**Plusieurs graines** :
```bash
python compare_ga_nn1.py --sizes 16 --sizes-2d 32,50 --gens-2d 100 --mutation-bits 5 --crossover block --n-elite 4 --seeds 0,1,2,3,4 --out-dir mes_resultats_multiseed
```

### Options

| Option | Défaut | Description |
|---|---|---|
| `--partner-dir CHEMIN` | `MS_PARTNER_DIR` | dossier partenaire (lecture seule) |
| `--sizes 16,32,...` | `16,32,50,64,100,128` | tailles 1D |
| `--sizes-2d 16,32,...` | `16,32,50,64,100,128` | tailles 2D |
| `--pop-1d N` | 64 | population 1D |
| `--gens-1d N` | 60 | générations 1D |
| `--pop-2d N` | 32 | population 2D |
| `--gens-2d N` | 25 | générations 2D (**100 recommandé**) |
| `--refine-iters-1d N` | 60 | itérations d'affinage 1D |
| `--refine-iters-2d N` | 120 | itérations d'affinage 2D |
| `--refine-cand-2d N` | 32 | bits testés par itération d'affinage 2D |
| `--mutation-bits K` | 0 | si K > 0 : chaque enfant subit l'inversion de 1 à K bits au hasard (**5 recommandé**). Si 0 : ancien comportement, chaque bit inversé avec une probabilité de 0,1 |
| `--crossover {uniform,block}` | `uniform` | croisement bit à bit, ou par **bloc** rectangulaire (2D) / segment (1D) (**block recommandé**) |
| `--n-elite N` | 1 | nombre de meilleurs individus conservés tels quels à chaque génération (**4 recommandé**) |
| `--seed N` | 42 | graine (calcul à une graine) |
| `--seeds 0,1,2` | – | campagne multi-graines |
| `--skip-2d` | – | ne fait que le 1D |
| `--skip-refine` | – | sans affinage local |
| `--quick` | – | essai rapide à N = 16 |
| `--judge {local,official}` | `local` | `official` n'est pas utilisable (le script s'arrête). Les métriques officielles sont ajoutées en colonnes à la place |
| `--out-dir CHEMIN` | `outputs/` | dossier de sortie |

**Budgets :**

- 1D : 64 × (60 + 1) = **3 904** évaluations par GA ;
- 2D avec `--gens-2d 100` : 32 × (100 + 1) = **3 232** évaluations par GA ;
- l'affinage ajoute ses propres évaluations, comptées dans la colonne `physics_evals`.

### Sorties (dans `--out-dir`)

| Fichier | Contenu |
|---|---|
| `comparison_ga_vs_nn1.csv` | une ligne par (dimension, N, méthode) : `Dmax_db`, `PeakRed_db`, `eta_vis` (juge local), `Dmax_officiel_db`, `PeakRed_officiel_db`, `eta_vis_officiel` (simulateur officiel, 2D), `physics_evals`, `elapsed_s`, `feasible`, `seed` |
| `comparison_ga_vs_nn1.json` | les mêmes résultats, plus pour chaque ligne la clé `extra` : codes de départ (`codes_initialisation`) et code final (`best_bits`), ainsi que l'historique de convergence |
| `figures/` | figures d'origine du banc (convergence, métriques finales, diagrammes) |
| `comparison_ga_vs_nn1_multiseed.csv/.json`, `figures/multiseed_summary.png` | avec `--seeds` |

Pendant le calcul, seules les lignes `GA depart aleatoire` et `GA depart NN1` s'affichent dans le terminal. Toutes les méthodes sont dans le tableau récapitulatif final et dans le CSV.

### Vérifications utiles

```bash
# les Golay exacts sont-ils dans le résultat ?
grep "Turyn" mes_resultats_golay/comparison_ga_vs_nn1.csv

# la chaîne complète existe-t-elle à toutes les tailles en 1D ? (6 lignes attendues)
grep "1D" mes_resultats_golay/comparison_ga_vs_nn1.csv | grep "refs officielles + affinage"

# codes de départ utilisés par chaque méthode
grep -o '"codes_initialisation": \[[^]]*\]' mes_resultats_golay/comparison_ga_vs_nn1.json | head
```

### Extraire un code final du JSON

Exemple : la meilleure séquence 1D à N = 100 de la chaîne complète, en `.npy` et en `.csv`.
```bash
python -c "
import json, numpy as np
d = json.load(open('mes_resultats_golay/comparison_ga_vs_nn1.json'))
r = [r for r in d['results'] if r['dimension'] == '1D' and r['N'] == 100
     and r['method'] == 'GA NN1 + refs officielles + affinage local'][0]
b = np.array(r['extra']['best_bits'], dtype=np.uint8)
print('Dmax =', r['Dmax_db'], 'dB ; N =', b.size)
np.save('mes_resultats_golay/sequence_1d_N100.npy', b)
np.savetxt('mes_resultats_golay/sequence_1d_N100.csv', b[None], fmt='%d', delimiter=',')
"
```

---

## Figures de synthèse : `figures_presentation.py`

```bash
python figures_presentation.py mes_resultats_golay/comparison_ga_vs_nn1.csv
```
Il faut donner le **fichier CSV**, pas le dossier. Les figures sont écrites **dans le dossier du CSV** :

| Figure | Contenu |
|---|---|
| `fig1_comparaison_methodes.png` | Dmax finale en fonction de N, pour 4 méthodes : NN1 seul, GA aléatoire + affinage, GA départ NN1 + affinage, chaîne complète. Plus la **meilleure référence** à chaque N, en carrés gris creux non reliés : ce ne sont pas les mêmes codes d'un N à l'autre. Un point bleu **dans** un carré : la chaîne retrouve la référence. Un carré **au-dessus** du point bleu : la chaîne fait mieux. La borne de Golay (3 dB) est tracée |
| `fig2_meilleur_code_par_N.png` | pour chaque N, le **meilleur code à appliquer**. Barre grise : c'est une référence. Barre bleue : il est produit par l'IA (seule ou + GA). Le nom du code est écrit dans la barre. Un losange noir indique le résultat de la chaîne complète |

Règles de lecture :

- en 2D, la Dmax du **simulateur officiel** est utilisée quand elle existe ;
- en cas d'égalité (à 0,001 dB près), le résultat est attribué à l'étape **la plus simple** qui l'atteint (référence, puis NN1 seul, puis GA…), puisque les étapes suivantes n'ont rien apporté ;
- l'étiquette « NN1 seul » désigne la séquence NN1 en 1D, et la matrice séparable (produit de séquences NN1) en 2D.

---

## Production : `generer_matrice.py`

Ce script produit **la** meilleure matrice 2D (ou séquence 1D) pour une configuration donnée :

1. population de départ : codes NN1 (si disponibles pour ce N) + références officielles + Golay exacts + aléatoires ;
2. GA (réglages corrigés par défaut) avec le juge **réglé sur la configuration** ;
3. affinage local ;
4. étapes 1 à 3 pour chaque graine ;
5. on garde le meilleur candidat parmi **tous** : codes de départ, résultats du GA, résultats de l'affinage, toutes graines confondues ;
6. on calcule ses métriques avec le simulateur officiel et on enregistre tout.

### Commandes

**2D**, pas en longueurs d'onde :
```bash
python generer_matrice.py --n 100 --dx 0.45 --dy 0.30 --theta 30 --phi 0 --seeds 0,1,2 --out-dir matrice_100_obl
```

**2D**, pas en mm et fréquence en GHz :
```bash
python generer_matrice.py --n 64 --pas-mm 5 --freq-ghz 30 --theta 0 --seeds 0,1,2,3,4 --out-dir matrice_64_30GHz
```

**2D**, λ/2 en incidence normale :
```bash
python generer_matrice.py --n 100 --out-dir matrice_100
```

**1D** :
```bash
python generer_matrice.py --dim 1d --n 100 --dx 0.5 --theta 0 --out-dir sequence_100
python generer_matrice.py --dim 1d --n 50 --dx 0.45 --theta 30 --seeds 0,1,2 --out-dir sequence_50_obl
```

**Essai rapide** (environ 30 s) :
```bash
python generer_matrice.py --n 50 --dx 0.45 --dy 0.30 --theta 30 --seeds 0 --gens 30 --out-dir essai_50
```

**Ajouter des codes à la population de départ** (par exemple la sortie de `utiliser.py` du projet NN1) :
```bash
python generer_matrice.py --n 50 --dx 0.45 --dy 0.30 --theta 30 \
    --codes-en-plus ".../projet_ia_tandem/sequence_codage.npy" \
    --out-dir matrice_50_avec_nn1
```
En 2D, une séquence de N bits est transformée automatiquement en matrice N×N (produit extérieur). Une matrice N×N est utilisée telle quelle. Pour retrouver le fichier :
```bash
find ~/Documents -name sequence_codage.npy
```

### Options

| Option | Défaut | Description |
|---|---|---|
| `--dim {1d,2d}` | `2d` | séquence 1D ou matrice 2D |
| `--n N` | **obligatoire** | taille (N bits, ou matrice N×N) |
| `--dx X` | 0,5 | pas en x, en longueurs d'onde |
| `--dy Y` | = dx | pas en y, en longueurs d'onde (2D) |
| `--pas-mm P` | – | pas en mm (avec `--freq-ghz`, remplace `--dx`) |
| `--pas-mm-y P` | = `--pas-mm` | pas en y en mm |
| `--freq-ghz F` | – | fréquence en GHz (avec `--pas-mm`) |
| `--theta T` | 0 | angle d'incidence θ (degrés) |
| `--phi P` | 0 | angle d'incidence φ (degrés, 2D) |
| `--seeds 0,1,2` | `0,1,2` | graines. La meilleure est gardée |
| `--pop N` | 32 (2D) / 64 (1D) | taille de la population |
| `--gens N` | 100 (2D) / 60 (1D) | nombre de générations |
| `--mutation-bits K` | 5 | mutation : 1 à K bits inversés par enfant |
| `--crossover {uniform,block}` | `block` | type de croisement |
| `--n-elite N` | 4 | élites conservées |
| `--refine-iters N` | 120 (2D) / 60 (1D) | itérations d'affinage |
| `--refine-cand N` | 32 | bits testés par itération (2D) |
| `--partner-dir CHEMIN` | `MS_PARTNER_DIR` | dossier des codes NN1 |
| `--codes-en-plus F1.npy F2.npy …` | – | codes ajoutés au départ |
| `--out-dir CHEMIN` | `matrice_finale` / `sequence_finale` | dossier de sortie |

Limite : en 2D, seulement des matrices **carrées** (N×N).

### Sorties

**2D** (dans `--out-dir`) :

| Fichier | Contenu |
|---|---|
| `affinage_2d_meilleure.npy` | **la matrice à fabriquer** (uint8, forme `(N, N)`) |
| `affinage_2d_meilleure.csv` | la même matrice : 0/1 séparés par des virgules, une ligne de fichier par ligne de matrice |
| `affinage_2d_resultat.json` | `configuration` (NX, NY, dx/λ, dy/λ, θ, φ, pas en mm, fréquence), `meilleure` (nom du code, métriques **officielles**, seuil eta_vis), `reglages`, `classement_juge_local` (tous les candidats, du meilleur au moins bon) |

**1D** : `sequence_1d_meilleure.npy`, `sequence_1d_meilleure.csv` et `sequence_1d_resultat.json`, sur le même modèle.

Les noms de fichiers 2D sont ceux qu'attend `verifier_matrice.py`, qui avait été écrit pour `affinage_2d.py`.

### Lire la matrice

```bash
# aperçu
python -c "import numpy as np; B = np.load('matrice_100_obl/affinage_2d_meilleure.npy'); print(B.shape, B.dtype); print(B)"

# en entier
python -c "import numpy as np, sys; np.set_printoptions(threshold=sys.maxsize, linewidth=400); print(np.load('matrice_100_obl/affinage_2d_meilleure.npy'))"
```
Relire le CSV dans un autre script Python :
```python
import numpy as np
B = np.loadtxt("matrice_100_obl/affinage_2d_meilleure.csv", delimiter=",", dtype=np.uint8)
```
Pour ouvrir le CSV dans LibreOffice Calc, choisis la virgule comme séparateur.

---

## Vérification indépendante : `verifier_matrice.py`

```bash
python verifier_matrice.py matrice_100_obl      # matrice 2D
python verifier_matrice.py sequence_100         # séquence 1D (détectée automatiquement)
python verifier_matrice.py                      # sans argument : dossier courant
```
Le script détecte automatiquement s'il s'agit d'une séquence 1D (`sequence_1d_meilleure.npy` présent, sans matrice 2D) ou d'une matrice 2D.

Il effectue trois contrôles :

1. **Cohérence** : il relit le `.npy` et la configuration enregistrée dans le JSON, réévalue avec le **simulateur officiel**, et compare aux métriques enregistrées. L'écart doit être nul.
2. **Calcul indépendant** : il recalcule le diagramme par **somme directe** du facteur de réseau, sans FFT et sans le code des collègues. En 2D, sur une grille (θ, φ) de 361 × 720 avec une quadrature d'angle solide exacte. En 1D, sur 20 001 points en u avec une moyenne trapézoïdale. Il compare la Dmax obtenue à l'officielle. Tolérance : 0,3 dB (les grilles diffèrent, et le pic exact peut tomber entre deux points).
3. **Figure** : `verification_matrice.png` en 2D (diagramme (u, v), matrice, coupes) ou `verification_sequence_1d.png` en 1D (diagramme en θ, séquence).

Résultat attendu : « OK » aux contrôles 1 et 2.

---

## Codes de référence

| Référence | Dim. | Source | Tailles où elle est **exacte** | Ailleurs |
|---|---|---|---|---|
| Rudin-Shapiro (reproduite) | 1D | `physics/reference_codes.py` | puissances de 2 | tronquée |
| Rudin-Shapiro 1D (officiel) | 1D | simulateur | puissances de 2 | tronquée |
| MPS-MaxMF / MPS-Alt 1D (officiel) | 1D | simulateur | MaxMF : 50 et 64 ; Alt : 50 | absente |
| **Golay 1D exact (construction de Turyn)** | 1D | `physics/golay_1d.py` | **N = 2^a · 10^b · 26^c** (16, 20, 26, 32, 40, 52, 64, 100, 128, 200, 260…) | n'existe pas (ex. 50) |
| Golay-RS séparable (reproduite / officiel) | 2D | `reference_codes.py` / simulateur | puissances de 2 | tronquée |
| Golay 2D Lüke (officiel) | 2D | simulateur | puissances de 2 | tronquée |
| MPS-MaxMF / MPS-Alt 2D (officiel) | 2D | simulateur | MaxMF : 50 et 64 ; Alt : 50 | absente |
| **Golay 2D séparable exact (Turyn)** | 2D | `physics/golay_1d.py` | N = 2^a · 10^b · 26^c | n'existe pas |
| **Golay 2D non séparable exact (Turyn)** | 2D | `physics/golay_1d.py` | N = 2^a · 10^b · 26^c | n'existe pas |

**Pourquoi les Golay de Turyn ont été ajoutés.** Le simulateur construit Lüke et Rudin-Shapiro par doublements successifs (1 → 2 → 4 → …), ce qui ne donne que des **puissances de 2**. Aux autres tailles, il coupe un code plus long, et le résultat n'est plus un code de Golay. Les paires de Golay de base de longueur 10 et 26, combinées par le **produit de Turyn** et par doublement, donnent des codes exacts pour toutes les longueurs 2^a · 10^b · 26^c. Chaque paire construite est **vérifiée** : la somme des autocorrélations doit être nulle hors de l'origine. À N = 100, en 2D, cela donne 3,06 dB au lieu de 8,34 (Lüke tronqué). Aux puissances de 2, les valeurs sont identiques à celles du simulateur.

Construire un code à la main :
```bash
python -c "
from physics.golay_1d import golay_1d_bits, golay_2d_bits, golay_2d_separable_bits
print(golay_1d_bits(100))              # séquence 1D de 100 bits
print(golay_2d_bits(100).shape)        # matrice 100 x 100 non séparable
print(golay_2d_separable_bits(50))     # None : pas de Golay de longueur 50
"
```

---

## Pipeline principal : `main.py`

Le pipeline principal n'a pas été modifié.

```bash
python main.py --mode 1D --size 16 --samples 10000 --model cnn --epochs 50 --seed 42
python main.py --mode 2D --size 8 --samples 1500 --model cnn --epochs 50 --seed 42
```

| Option | Description |
|---|---|
| `--mode {1D,2D}` | géométrie du réseau |
| `--size N` | taille 1D, ou taille M = N en 2D |
| `--samples N` | nombre d'échantillons |
| `--model {mlp,cnn}` | architecture du modèle de substitution |
| `--epochs N` | nombre d'époques |
| `--batch-size N` | taille des lots |
| `--lr FLOAT` | taux d'apprentissage |
| `--seed N` | graine globale |
| `--ga-gens N` | générations du GA |
| `--sa-pool N` | taille du pool d'optimisation assistée |
| `--sa-rounds N` | nombre de tours d'assistance |

Sorties : `outputs/`, `outputs/data/`, `outputs/models/`, `outputs/figures/`.

---

## Modifications apportées sur la branche `corrections-ga`

Les modifications sont listées dans l'ordre où elles ont été faites. Pour voir les commits correspondants : `git log --oneline`.

### 1. Validation par le simulateur officiel

**Fichiers :** `physics/official_backend.py` (nouveau), `compare_ga_nn1.py`.

- **Problème :** les résultats n'étaient calculés qu'avec le juge local (réimplémentation), sans contrôle par le simulateur de l'équipe.
- **Correction :** chaque ligne 2D du CSV reçoit les métriques du **simulateur officiel** (colonnes `*_officiel_*`). Le juge local et le simulateur concordent à environ 0,01 dB, avec parfois un écart d'environ 0,1 dB dû à un pic hors grille. Les références officielles (Lüke, MPS) sont ajoutées au tableau.
- `official_backend.py` fournit : `AVAILABLE`, `official_metrics_2d` (FFT 512), `official_metrics_1d` (FFT 1024), `official_references_1d` et `official_references_2d`.

### 2. Algorithme génétique corrigé

**Fichiers :** `config.py`, `optimization/optimizers.py`, `optimization/local_refine.py`, `compare_ga_nn1.py`.

- **Problème 1 : la mutation détruisait les bons codes.** Chaque bit était inversé avec une probabilité de 0,1, soit environ 250 bits sur une matrice 50×50. Test : des enfants de Golay-RS 64×64 (5,96 dB) passaient en moyenne à 9,1 dB. En 2D, le GA n'améliorait **jamais** son meilleur code de départ.
  **Correction :** option `--mutation-bits K`, qui inverse 1 à K bits par enfant.
- **Problème 2 : le croisement uniforme mélangeait les codes bit à bit**, et cassait leur structure.
  **Correction :** option `--crossover block`, qui échange un bloc rectangulaire (2D) ou un segment (1D).
- **Problème 3 : un seul élite conservé.**
  **Correction :** option `--n-elite N`.
- **Problème 4 : l'affinage local s'arrêtait trop tôt.** Il s'arrêtait dès qu'un lot de 32 bits testés ne donnait aucune amélioration (`else: break`), alors que les autres bits n'avaient pas été essayés.
  **Correction :** l'affinage va jusqu'au bout de ses itérations.
- Par défaut, les options gardent l'ancien comportement (`--mutation-bits 0`, `--crossover uniform`, `--n-elite 1`). Réglages recommandés : `--mutation-bits 5 --crossover block --n-elite 4 --gens-2d 100`.

### 3. Références officielles au départ du GA

**Fichiers :** `compare_ga_nn1.py`, `physics/official_backend.py`.

- Nouvelle méthode **`GA depart NN1 + refs officielles`** (et sa ligne « + affinage local »), en 1D et en 2D, avec le même budget que les autres. Les références (Lüke, MPS, Golay-RS, Rudin-Shapiro) remplacent une partie des individus aléatoires.
- En 1D, ajout des références MPS 1D (à 50 et 64) et de Rudin-Shapiro officiel (toutes tailles).

### 4. Séparation « IA seule » / « chaîne complète »

**Fichiers :** `optimization/load_nn1.py`, `compare_ga_nn1.py`, `physics/official_backend.py`.

- **Problème :** la population « GA départ NN1 » contenait déjà Golay-RS (2D) ou Rudin-Shapiro (1D). À 32, 64 et 128, son résultat **était** cette référence, et on l'attribuait à l'IA.
- **Correction :** option `include_refs` dans `warmstart_population_1d/2d`. Par défaut, elle vaut `True` (ancien comportement), et le banc l'appelle avec `False`.
  - `GA depart NN1` ne contient plus que les codes NN1 + aléatoires : c'est **l'apport de l'IA seule** ;
  - les références sont toutes dans `GA depart NN1 + refs officielles` : c'est **l'apport de la chaîne complète**.
- Ajout de « Golay-RS séparable 2D (officiel) », identique bit à bit à la version reproduite (vérifié à 16, 50 et 64).
- Correction d'un bug : quand un code en double était retiré de la population, la liste des noms était décalée par rapport aux codes.

### 5. Figures de synthèse

**Fichier :** `figures_presentation.py` (nouveau). Voir [Figures de synthèse](#figures-de-synthèse--figures_presentationpy).

### 6. Chaîne de production et vérification

**Fichiers :** `generer_matrice.py` (nouveau), `verifier_matrice.py` (nouveau), `physics/exact_judge.py`.

- `generer_matrice.py` : production de la meilleure matrice pour une configuration donnée (voir [Production](#production--generer_matricepy)), avec sortie `.npy`, `.csv` et `.json`.
- `verifier_matrice.py` : vérification indépendante (venant du projet NN1), adaptée pour accepter un dossier en argument et pour vérifier aussi le 1D.
- **Bug corrigé dans le juge (`exact_judge.py`) : signe de la phase d'incidence.** Le juge évaluait le diagramme en u + u_s, alors que l'affinage calculait l'effet d'un bit inversé en u − u_s. En incidence normale (u_s = 0), cela ne changeait rien. En **incidence oblique**, l'affinage pouvait accepter des inversions qui **empiraient** la matrice (test : 4,68 → 4,94 dB). Après correction :
  - l'écart entre la mise à jour incrémentale et le recalcul complet passe de 3·10⁻³ à 10⁻¹⁰ ;
  - juge local et simulateur officiel donnent la **même** Dmax à θ = 0°, 30° et 45° ;
  - l'affinage améliore toujours (4,50 → 4,26 dB).

  Les résultats de `compare_ga_nn1.py`, calculés en incidence normale, ne sont **pas** affectés.

### 7. Mode 1D

**Fichiers :** `generer_matrice.py`, `verifier_matrice.py`, `physics/official_backend.py`, `physics/golay_1d.py` (nouveau).

- `generer_matrice.py --dim 1d` : même chaîne pour une séquence de N bits.
- `verifier_matrice.py` : fonction `verifier_1d()`.
- Métriques officielles 1D calculées sur une FFT de 1024 points (comme `simulateur_1d.py`). Avec la valeur par défaut du simulateur (256), l'écart avec le juge local atteignait 0,1 dB en incidence oblique. Avec 1024, il est inférieur à 0,01 dB.

### 8. Codes de Golay exacts (construction de Turyn)

**Fichiers :** `physics/golay_1d.py`, `compare_ga_nn1.py`, `generer_matrice.py`.

- Codes de Golay exacts 1D, 2D séparables et 2D **non séparables** pour N = 2^a · 10^b · 26^c, ajoutés aux références des deux scripts (voir [Codes de référence](#codes-de-référence)).
- Conséquence : à N = 100, la meilleure référence passe de 5,68 à **3,00 dB** en 1D, et de 8,34 à **3,06 dB** en 2D. La chaîne part désormais de ces codes.

### 9. `.gitignore`

Le `.gitignore` contient, en plus des lignes d'origine, les lignes suivantes (à vérifier avec `cat .gitignore`) :
```
.vscode/
mes_resultats*/
*.patch
matrice_*/
essai_*/
sequence_*/
```
Les dossiers de résultats et les fichiers de patch ne sont pas versionnés. .

---

## Reproduire tous les résultats, de A à Z

```bash
# 0. Se placer dans le dépôt, activer le venv, déclarer le dossier "tache 2 reseau separable"
cd .../ms_diffusion_ai_git
source ".../projet_ia_tandem/.venv/bin/activate"
export MS_PARTNER_DIR="/tache 2 reseau separable"
git checkout corrections-ga
git status                                   # doit être propre

# 1. Vérifier que le simulateur officiel est trouvé
python -c "from physics import official_backend as ob; print('simulateur officiel disponible :', ob.AVAILABLE)"

# 2. Tests
python -m pytest -q

# 3. Comparaison complète 1D + 2D (toutes les tailles, GA corrigé, références et Golay exacts)
python compare_ga_nn1.py --gens-2d 100 --mutation-bits 5 --crossover block --n-elite 4 --out-dir mes_resultats_golay

# 4. Contrôles du résultat
grep "Turyn" mes_resultats_golay/comparison_ga_vs_nn1.csv
grep "1D" mes_resultats_golay/comparison_ga_vs_nn1.csv | grep "refs officielles + affinage"

# 5. Figures de synthèse
python figures_presentation.py mes_resultats_golay/comparison_ga_vs_nn1.csv

# 6. (facultatif) Robustesse : plusieurs graines
python compare_ga_nn1.py --sizes 16 --sizes-2d 32,50 --gens-2d 100 --mutation-bits 5 --crossover block --n-elite 4 --seeds 0,1,2,3,4 --out-dir mes_resultats_multiseed

# 7. Production d'une matrice 2D pour une configuration donnée, puis vérification
python generer_matrice.py --n 100 --dx 0.45 --dy 0.30 --theta 30 --phi 0 --seeds 0,1,2 --out-dir matrice_100_obl
python verifier_matrice.py matrice_100_obl

# 8. Production d'une séquence 1D, puis vérification
python generer_matrice.py --dim 1d --n 100 --dx 0.5 --theta 0 --out-dir sequence_100
python verifier_matrice.py sequence_100
```

Les dossiers `mes_resultats_*`, `matrice_*` et `sequence_*` sont ignorés par git : rien à committer après ces commandes.

---

## Résultats obtenus

Tous les calculs : graine 42, réglages `--gens-2d 100 --mutation-bits 5 --crossover block --n-elite 4`, λ/2, incidence normale. Les valeurs sont des Dmax en dB (plus bas = plus diffusant).

### Avant l'ajout des Golay exacts (populations séparées, `mes_resultats_separes`)

. Quand un code classique exact existe (puissances de 2 ; MPS à 50 et 64 en 1D), il est le meilleur, et la chaîne le retrouve sans le dépasser.

. Le GA dépasse la référence dans deux cas : 1D à N = 16, et 2D à N = 50.

. À N = 100, NN1 semblait la meilleure solution, mais seulement parce que le simulateur ne fournissait que des codes tronqués à cette taille. Le tableau suivant montre que ce n'était plus vrai une fois les Golay exacts ajoutés

### Avec les Golay exacts (attendu, à confirmer par `mes_resultats_golay`)

D'après les tests unitaires : à N = 100, Golay 1D exact = **3,00 dB**, Golay 2D non séparable exact = **3,06 dB**, Golay 2D séparable exact = 6,04 dB. La chaîne complète à 100 doit donc passer d'environ 3,52 à 3,00 (1D), et de 6,73 à 3,06 (2D). Les autres tailles ne changent pas : aux puissances de 2, ces codes égalent Lüke et Rudin-Shapiro, et à 50, ils n'existent pas.

### Lecture des résultats

- **La chaîne complète est la meilleure méthode, ou à égalité avec la meilleure, à presque toutes les tailles, en 1D comme en 2D. Seule exception : 1D, N = 16, où le GA à départ aléatoire trouve 2,34 dB contre 2,45 (écart dû au hasard, une seule graine). Par construction, la chaîne ne peut pas faire moins bien que la meilleure référence de sa population (élitisme), mais elle peut faire moins bien qu'un autre GA, qui suit une autre trajectoire aléatoire.

- **Là où un code algébrique exact existe** (N = 2^a · 10^b · 26^c : Golay, Lüke, Rudin-Shapiro), il atteint environ 3 dB, et la chaîne le retrouve sans le dépasser.
- **Là où il n'en existe pas** (N = 50), la chaîne **dépasse** la meilleure référence : 4,60 contre 5,13 dB en 2D (MPS-MaxMF amélioré par le GA).
- **Partir de NN1 aide le GA** : GA départ NN1 fait mieux que GA départ aléatoire à presque toutes les tailles.
- **NN1 seul** ne dépasse pas les références algébriques, mais fournit de meilleurs points de départ que le hasard.

### Exemple en incidence oblique (production)

`generer_matrice.py --n 50 --dx 0.45 --dy 0.30 --theta 30` (données NN1 de test) : codes de départ entre 5,0 (MPS-MaxMF) et 11,2 dB, puis GA à 4,50 dB, puis affinage à **4,26 dB** (officiel 4,31 dB). Vérification indépendante : écart de 0,000 dB.

---

## Git : commandes utiles

```bash
git status                     # fichiers modifiés et non committés
git diff                       # lignes modifiées depuis le dernier commit
git diff nom_du_fichier.py     # pour un seul fichier
git log --oneline -10          # 10 derniers commits
git log --oneline -3 -- physics/exact_judge.py   # derniers commits qui ont touché ce fichier
git show <hash>                # contenu d'un commit
```

**Enregistrer une modification :**
```bash
git add nom_du_fichier.py      # préparer le fichier pour le commit
git commit -m "Message clair : ce qui change et pourquoi"
git status                     # doit afficher « nothing to commit, working tree clean »
```

**Appliquer un patch reçu :**
```bash
git apply --check fichier.patch && git apply fichier.patch
git status                     # voir les fichiers modifiés
git add <fichiers modifiés>
git commit -m "..."
```

En cas d'erreur `already exists in working directory` ou `patch does not apply` : le patch est probablement **déjà appliqué**. Vérifie avec `git log --oneline` et `grep`.

À savoir :

- un **●** sur un onglet VS Code signale un fichier **non sauvegardé** (Ctrl+S). `git` ne voit que les fichiers enregistrés sur le disque ;
- les caractères `^[[200~` devant une commande viennent d'un copier-coller : retape la commande à la main ;
- **ne pas faire `git push`** sur le dépôt du collègue sans son accord. Pour partager la branche, une fois d'accord : `git push origin corrections-ga`.

---

## Tests

```bash
python -m pytest -q
```

Les tests couvrent notamment :

- le chargement des artefacts NN1 ;
- les conventions binaires ;
- les formes des séquences et matrices ;
- les métriques physiques ;
- l'alignement avec les métriques enregistrées ;
- les budgets du GA ;
- l'affinage local ;
- l'évaluation 2D par lots ;
- un smoke test du script de comparaison.

Lance-les **avant et après** chaque modification : le nombre de tests réussis ne doit pas baisser. Certains tests nécessitent PyTorch et le dossier partenaire.

---

## Limites connues

- **Une seule graine** dans les résultats principaux : pour des conclusions statistiques, utiliser `--seeds`.
- **NN1 est entraîné à λ/2 en incidence normale.** Dans le projet NN1, `simulateur_1d.py` fixe `DX = 0.5` et l'incidence normale, et ne garde que u > 0 (symétrie valable seulement en incidence normale). Les réglages `PAS_LAMBDA`, `THETA_INC_DEG` et `OBJECTIF` de `utiliser.py` sont donc **sans effet**. Ici, NN1 fournit des points de départ. L'adaptation à la configuration réelle est faite par le GA et l'affinage. Perspectives : réentraîner NN1 par configuration, ou conditionner le réseau par dx et θ.
- **Le GA améliore rarement une référence algébrique** : gain réel à 50 en 2D (4,60 contre 5,13), et à 16 en 1D.
- **Nom de méthode** : `GA depart NN1 + refs officielles` contient aussi les Golay de Turyn, qui ne viennent pas du simulateur.
- **`generer_matrice.py`** : matrices carrées uniquement en 2D.
- **`compare_ga_nn1.py`** : travaille à λ/2 en incidence normale. Pour une autre configuration, utiliser `generer_matrice.py`.
- **Simulateur officiel et dossier partenaire** : non inclus. Sans eux, une partie des résultats n'est pas recalculable.
- **Chemin partenaire par défaut** Windows dans `optimization/load_nn1.py` : sous Linux, utiliser `MS_PARTNER_DIR` ou `--partner-dir`.
- **Matrice affinée 100×100 ** : affinée pour dx = 0,45λ, dy = 0,30λ, θ = 30°, φ = 0° (aucune fréquence enregistrée). Dans `compare_ga_nn1.py`, elle sert seulement de code de départ à λ/2. Dans `generer_matrice.py`, elle est réévaluée à la configuration demandée.
- **Écart local / officiel en 2D** : parfois environ 0,1 dB, quand le simulateur officiel trouve un pic entre les points de la grille FFT.
