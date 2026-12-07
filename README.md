# Prédiction des charges d'assurance

Régression linéaire sur le jeu de données Kaggle « insurance » (1 337 personnes) : prédire les charges médicales annuelles (`charges`, en $) à partir de l'âge, du sexe, de l'IMC, du nombre d'enfants, du statut fumeur et de la région.

**Avancement** : semaine 1 (analyse exploratoire) terminée. Semaine 2 : préparation des données terminée ; baseline et analyse d'erreurs à venir. Semaine 3 (pipeline et optimisation) à venir.

## Structure

```
.
├── 01_EDA_insurance.ipynb    # semaine 1 : analyse exploratoire
├── 02_Preparation_donnees.ipynb  # semaine 2 : préparation des données
├── preprocessing.py          # pipeline de préparation réutilisable (semaine 2)
├── app_exploration.py        # dashboard Streamlit (bonus)
├── generate_report.py        # rapport automatique (bonus)
├── Presentation_1_*.pdf      # slides de la semaine 1 (+ version .pptx)
├── Presentation_2_*.pdf      # slides de la semaine 2, préparation (+ version .pptx)
├── requirements.txt
├── data/insurance.csv
├── figures/                  # graphiques (semaine 1) ; figures/semaine2/ pour la semaine 2
└── reports/                  # rapport ydata-profiling
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux : source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation

Depuis la racine du projet :

| Action | Commande |
|---|---|
| Analyse et graphiques | `jupyter lab`, puis ouvrir `01_EDA_insurance.ipynb` |
| Rapport automatique | `python generate_report.py` |
| Dashboard | `streamlit run app_exploration.py` |

## Résultats de la semaine 1

- **Données propres** : aucune valeur manquante, 1 doublon supprimé. 20 % de fumeurs.
- **Le tabac domine** : 32 050 $ de charges en moyenne (médiane 34 456 $) pour un fumeur contre 8 441 $ (médiane 7 346 $) pour un non-fumeur, soit × 3,8 en moyenne et × 4,7 en médiane.
- **L'IMC ne joue que chez les fumeurs** : corrélation avec les charges de 0,81 chez les fumeurs contre 0,08 chez les non-fumeurs. Un fumeur obèse coûte 41 558 $ en moyenne (médiane 40 904 $) contre 21 363 $ (médiane 20 167 $) pour un fumeur non obèse.
- **Sexe, région, enfants** : effets faibles ou nuls.
- **Cible asymétrique** (1,52) : `log(1 + charges)` la ramène à −0,09, à tester en semaine 2.

## Résultats de la semaine 2 (préparation des données)

- **Pipeline** : imputation de sécurité (médiane / valeur la plus fréquente), `OneHotEncoder(drop="first")` pour les 3 variables catégorielles, `StandardScaler` pour les numériques. 6 colonnes brutes deviennent 8 colonnes. Tout est appris sur le train uniquement.
- **Bonus** : `smoker × bmi` est justifiée (R² en validation croisée de 0,72 à 0,82 ; erreur moyenne de 4 393 $ à 3 133 $). `age²` n'apporte presque rien et n'est pas retenue.
- **Utilisation** : `build_preprocessor(["smoker_x_bmi"])` s'intègre dans un `Pipeline` scikit-learn (voir `preprocessing.py`).

## Reproductibilité

Seed fixe : `42`. Pillow est limité à `< 12` dans `requirements.txt` car `ydata-profiling` plante avec Pillow 12 ou plus.

## Données

Kaggle, « Medical Cost Personal Datasets » : voir la page du jeu de données pour la licence.
