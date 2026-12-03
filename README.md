# Prédiction des charges d'assurance

Projet de régression linéaire sur le jeu de données Kaggle « insurance » (≈ 1 338 personnes) : prédire les charges médicales annuelles (`charges`, en $) à partir de l'âge, du sexe, de l'IMC, du nombre d'enfants, du statut fumeur et de la région.

Le projet se déroule en 3 semaines, avec une présentation à la fin de chacune :

| Semaine | Contenu | État |
|---|---|---|
| 1 | Analyse exploratoire (EDA) | Terminée |
| 2 | Préparation des données et premier modèle (baseline) | À faire |
| 3 | Pipeline scikit-learn et optimisation (Ridge, Lasso) | À faire |

## Structure du projet

```
.
├── 01_EDA_insurance.ipynb                     # Semaine 1 : notebook d'analyse
├── app_exploration.py                         # Semaine 1 (bonus) : dashboard Streamlit
├── generate_report.py                         # Semaine 1 (bonus) : rapport automatique
├── Presentation_1_EDA_charges_assurance.pdf   # Slides de la présentation 1
├── Presentation_1_EDA_charges_assurance.pptx  # Même présentation, modifiable
├── requirements.txt                           # Bibliothèques Python
├── data/
│   └── insurance.csv                          # Jeu de données Kaggle
├── figures/                                   # 10 graphiques avec encadré « Comment lire »
│   └── slides/                                # Mêmes graphiques sans encadré (pour les slides)
└── reports/
    └── rapport_eda_ydata.html                 # Rapport ydata-profiling
```

## Installation

Prérequis : Python 3.10 ou plus récent.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

Toutes les commandes se lancent depuis la racine du projet (les chemins sont relatifs).

| Action | Commande |
|---|---|
| Refaire l'analyse et régénérer les graphiques | `jupyter lab` puis exécuter `01_EDA_insurance.ipynb` |
| Générer le rapport automatique | `python generate_report.py` (sortie : `reports/rapport_eda_ydata.html`) |
| Lancer le dashboard d'exploration | `streamlit run app_exploration.py` |

## Résultats de la semaine 1

Principaux constats de l'analyse exploratoire (détails et graphiques dans le notebook) :

- **Données propres** : aucune valeur manquante, 1 doublon exact supprimé, soit 1 337 personnes. Environ 1 personne sur 5 est fumeuse (274).
- **Le tabac est le premier facteur de coût** : 32 050 $ en moyenne pour un fumeur contre 8 441 $ pour un non-fumeur (× 3,8). Corrélation avec les charges : 0,79.
- **L'IMC ne joue que chez les fumeurs** : corrélation IMC–charges de 0,08 chez les non-fumeurs contre 0,81 chez les fumeurs, avec un saut net au-delà d'un IMC de 30. Un fumeur obèse coûte en moyenne 41 558 $ contre 21 363 $ pour un fumeur non obèse.
- **L'âge** augmente progressivement les charges (corrélation 0,30).
- **Sexe, région, nombre d'enfants** : effets faibles ou nuls (sexe : p = 0,69 ; région : p = 0,033).
- **La cible est asymétrique** (asymétrie 1,52) : la transformation `log(1 + charges)` la ramène à −0,09, mais deux populations (fumeurs et non-fumeurs) subsistent.

## Hypothèses de modélisation (semaine 2)

- **H1** : entraîner sur `log(1 + charges)` réduit l'asymétrie et améliore les résidus.
- **H2** : l'interaction `smoker × bmi` améliore nettement la baseline.
- **H3** : un terme `age²` capte la hausse non linéaire, si c'est justifié.
- **H4** : `sex` et `region` apportent peu (et sont sensibles pour de la tarification).

Protocole prévu : `train_test_split` 80/20 avec `random_state=42`, `OneHotEncoder` pour les variables catégorielles, `StandardScaler` pour les numériques, baseline `LinearRegression` évaluée en MAE, RMSE et R².

## Reproductibilité

- Seed fixe : `42` (`np.random.seed` dans le notebook ; `random_state=42` pour les découpages à venir).
- Les versions exactes des bibliothèques seront figées en fin de projet.
- Pillow est limité à `< 12` dans `requirements.txt` : `ydata-profiling` plante à l'export du rapport avec Pillow 12 ou plus.

## Workflow Git

Nous suivons un git flow simplifié :

- `main` : version stable, rendue à la fin de chaque semaine.
- `develop` : intégration du travail en cours.
- `feature/<sujet>` : une branche par tâche (par exemple `feature/eda`, `feature/pipeline`), fusionnée dans `develop` par pull request.

Les tâches sont suivies dans les issues du dépôt.

## Limites

- Petit échantillon (≈ 1 337 lignes) : une évaluation sur un seul découpage est instable, d'où la validation croisée prévue en semaine 3.
- `sex` et `region` sont des variables sensibles pour de la tarification d'assurance : leur usage est à discuter.
- Le jeu de données est public et ne reflète pas nécessairement un portefeuille réel d'assurés.

## Source des données

Jeu de données Kaggle « Medical Cost Personal Datasets » (insurance charges). Se référer à la page Kaggle pour la licence et les conditions d'usage.
