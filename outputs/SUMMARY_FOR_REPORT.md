# Synthese pour le rapport

## Comparaison mono-seed (GA purs puis affinage separe)

### 1D
|N|Methode|Dmax (dB)|PeakRed (dB)|eta_vis|evaluations physiques|
|---:|---|---:|---:|---:|---:|
|16|GA depart aleatoire|2.4487|9.5946|1.0|3904|
|16|GA depart NN1|2.3375|9.7058|1.0|3904|
|16|GA aleatoire + affinage local|2.4487|9.5946|1.0|4864|
|16|GA NN1 + affinage local|2.3375|9.7058|1.0|4864|
|32|GA depart aleatoire|3.4214|11.6312|1.0|3904|
|32|GA depart NN1|3.0103|12.0412|1.0|3904|
|32|GA aleatoire + affinage local|3.4214|11.6312|1.0|5824|
|32|GA NN1 + affinage local|3.0103|12.0412|1.0|5824|
|50|GA depart aleatoire|4.1387|12.8517|1.0|3904|
|50|GA depart NN1|3.3339|13.6574|1.0|3904|
|50|GA aleatoire + affinage local|3.9458|13.0466|1.0|6904|
|50|GA NN1 + affinage local|3.1353|13.8571|1.0|6904|
|64|GA depart aleatoire|4.3061|13.7569|1.0|3904|
|64|GA depart NN1|3.0086|15.0554|1.0|3904|
|64|GA aleatoire + affinage local|4.0329|14.0295|1.0|7744|
|64|GA NN1 + affinage local|3.0086|15.0554|1.0|7744|
|100|GA depart aleatoire|4.9143|15.087|1.0|3904|
|100|GA depart NN1|3.5174|16.4868|1.0|3904|
|100|GA aleatoire + affinage local|4.0465|15.9548|1.0|9904|
|100|GA NN1 + affinage local|3.5174|16.4868|1.0|9904|
|128|GA depart aleatoire|4.8874|16.1848|1.0|3904|
|128|GA depart NN1|3.0103|18.0618|1.0|3904|
|128|GA aleatoire + affinage local|4.6558|16.4163|1.0|11584|
|128|GA NN1 + affinage local|3.0103|18.0618|1.0|11584|

Budget GA purs : 1D pop ? (gens + 1) = 64 ? (60 + 1) = 3904 ; 2D = 32 ? (25 + 1) = 832. Les lignes + affinage sont presentes avec budget total GA + affinage, pas comme budget GA pur.

### 2D
|N|Methode|Dmax (dB)|PeakRed (dB)|eta_vis|evaluations physiques|
|---:|---|---:|---:|---:|---:|
|16|GA depart aleatoire|6.5049|17.284|0.831|832|
|16|GA depart NN1|5.0795|19.1549|0.6885|832|
|16|GA aleatoire + affinage local|5.9473|17.8222|0.8191|4672|
|16|GA NN1 + affinage local|4.7489|19.5177|0.6879|4672|
|32|GA depart aleatoire|7.6761|22.3848|0.7926|832|
|32|GA depart NN1|6.0028|24.0824|0.7678|832|
|32|GA aleatoire + affinage local|7.1127|22.965|0.7926|4672|
|32|GA NN1 + affinage local|6.0028|24.0824|0.7678|4672|
|50|GA depart aleatoire|8.4338|25.4374|0.7776|832|
|50|GA depart NN1|6.4758|27.5335|0.7386|832|
|50|GA aleatoire + affinage local|7.6452|26.2257|0.7783|4672|
|50|GA NN1 + affinage local|5.975|28.0391|0.7396|4672|
|64|GA depart aleatoire|8.5699|27.4421|0.7914|832|
|64|GA depart NN1|5.9588|30.1944|0.7989|832|
|64|GA aleatoire + affinage local|8.2781|27.7312|0.7893|4672|
|64|GA NN1 + affinage local|5.9588|30.1944|0.7989|4672|
|100|GA depart aleatoire|9.2166|30.7181|0.787|832|
|100|GA depart NN1|6.8848|33.1284|0.7555|832|
|100|GA aleatoire + affinage local|8.7878|31.1437|0.787|4672|
|100|GA NN1 + affinage local|6.8496|33.1607|0.7556|4672|
|128|GA depart aleatoire|9.2617|32.8316|0.778|832|
|128|GA depart NN1|5.9976|36.1236|0.7782|832|
|128|GA aleatoire + affinage local|8.9961|33.0922|0.7781|4672|
|128|GA NN1 + affinage local|5.9976|36.1236|0.7782|4672|

Budget GA purs : 1D pop ? (gens + 1) = 64 ? (60 + 1) = 3904 ; 2D = 32 ? (25 + 1) = 832. Les lignes + affinage sont presentes avec budget total GA + affinage, pas comme budget GA pur.

## Campagne multi-seeds rapide
La campagne rapide executee contient les graines 0,1,2 et est issue de `comparison_ga_vs_nn1_multiseed.csv`.

|Dimension|N|Methode|Dmax mean|Dmax std|PeakRed mean|eta_vis mean|evals mean|
|---|---:|---|---:|---:|---:|---:|---:|
|1D|16|GA depart aleatoire|3.0801000000000003|0.25675211131881026|8.961800000000002|1.0|32.0|
|1D|16|GA depart NN1|2.6335666666666664|0.20935074768329723|9.408666666666667|1.0|32.0|
|1D|16|GA aleatoire + affinage local|3.0801000000000003|0.25675211131881026|8.961800000000002|1.0|112.0|
|1D|16|GA NN1 + affinage local|2.6335666666666664|0.20935074768329723|9.408666666666667|1.0|112.0|

## Validation du juge local
Backend : `local_reimplementation`; package officiel/simulateur equivalent disponible : non. Erreur maximale sur les artefacts disponibles : Dmax 0.0219548 dB, PeakRed 0.022016 dB, eta_vis 3.33067e-16.

## Alignement N=100 et limites
- La matrice affin?e N=100 provient de m?tadonn?es dx/lambda=0.45, dy/lambda=0.30, theta_inc=30 deg, phi_inc=0 deg; aucune fr?quence n?est renseign?e.
- Dans le benchmark elle est utilis?e uniquement comme code de d?part binaire pour une configuration de juge dx=dy=0.5, incidence normale; les configurations ne sont pas d?clar?es identiques.
- Les g?n?rateurs L?ke, MPS-MaxMF, MPS-Alt et Golay 2D Luke ne sont pas disponibles/reproduits de mani?re v?rifi?e et restent marqu?s absent / non reproduit.
- Aucune fr?quence, article, g?n?rateur ou package absent n?a ?t? invent?.
- Les r?f?rences Rudin-Shapiro et Golay-RS s?parable sont les r?f?rences reproducibles pr?sentes dans le projet.
