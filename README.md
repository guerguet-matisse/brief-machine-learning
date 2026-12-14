# Prédiction des charges d'assurance

Régression linéaire sur le jeu de données Kaggle « insurance » (1 337 personnes) : prédire les charges médicales annuelles (`charges`, en $) à partir de l'âge, du sexe, de l'IMC, du nombre d'enfants, du statut fumeur et de la région.

**Avancement** : semaine 1 (analyse exploratoire) terminée. Semaine 2 : préparation des données terminée ; baseline et analyse d'erreurs à venir. Semaine 3 : pipeline final, validation croisée, sauvegarde et script de prédiction terminés.

## Structure

```
.
├── 01_EDA_insurance.ipynb    # semaine 1 : analyse exploratoire
├── 02_Preparation_donnees.ipynb  # semaine 2 : préparation des données
├── preprocessing.py          # pipeline de préparation réutilisable (semaine 2)
├── 04_Pipeline_et_validation.ipynb  # semaine 3 : GridSearchCV, alpha, comparaison, joblib
├── 05_Residus_et_importance.ipynb  # bonus : résidus, importance par permutation, SHAP
├── track_mlflow.py           # bonus : suivi des expériences MLflow
├── app_prediction.py         # bonus : application Streamlit « Prédiction »
├── train_model.py            # semaine 3 : GridSearchCV, comparaison, sauvegarde du modèle
├── predict.py                # semaine 3 : charge le modèle et prédit
├── models/best_model.joblib  # pipeline final sauvegardé
├── RAPPORT_semaine3.md       # rapport de résultats de la semaine 3
├── app_exploration.py        # dashboard Streamlit (bonus)
├── generate_report.py        # rapport automatique (bonus)
├── Presentation_1_*.pdf      # slides de la semaine 1 (+ version .pptx)
├── Presentation_2_*.pdf      # slides de la semaine 2, préparation (+ version .pptx)
├── LEXIQUE.md                # lexique des termes techniques (+ version PDF)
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
| Notebook semaine 3 | `jupyter lab`, puis ouvrir `04_Pipeline_et_validation.ipynb` |
| Application de prédiction | `streamlit run app_prediction.py` |
| Suivi MLflow | `python track_mlflow.py`, puis `mlflow ui --backend-store-uri sqlite:///mlflow.db` |
| Résidus, importance, SHAP | `jupyter lab`, puis ouvrir `05_Residus_et_importance.ipynb` |
| Entraîner et sauvegarder le modèle | `python train_model.py` |
| Prédire un client | `python predict.py --age 45 --sex male --bmi 32.5 --children 2 --smoker yes --region southeast` |
| Prédire un fichier | `python predict.py --csv clients.csv --out predictions.csv` |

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

## Résultats de la semaine 3 (pipeline final)

`GridSearchCV` (5 plis sur le train) sur Ridge, Lasso et ElasticNet, avec et sans `smoker × bmi`. Détail dans `RAPPORT_semaine3.md`.

| Modèle | MAE CV | MAE test | RMSE test | R² test |
|---|---|---|---|---|
| Naïf (moyenne) | : | 9 081 $ | 12 013 $ | −0,001 |
| Régression linéaire (base) | 4 393 $ | 3 593 $ | 5 087 $ | 0,820 |
| Ridge / Lasso / ElasticNet (base) | 4 393 $ | 3 593 $ | 5 087 $ | 0,820 |
| **Régression linéaire + smoker×bmi (retenu)** | **3 133 $** | **2 594 $** | **3 906 $** | **0,894** |
| Ridge / Lasso / ElasticNet + smoker×bmi | 3 133 $ | 2 584 à 2 594 $ | 3 898 à 3 906 $ | 0,894 à 0,895 |

- **Seule `smoker × bmi` améliore** le modèle (MAE CV −29 %). La régularisation n'apporte rien : le meilleur `alpha` est le plus petit de la grille.
- **Modèle retenu** : régression linéaire + `smoker × bmi`, le plus simple à performance égale. Erreur moyenne de 2 594 $, soit 20 % de la charge moyenne.

### Bonus de la semaine 3

- **Résidus** : erreur centrée sur −1 522 $ (médiane), longue queue de sous-estimations. Les fumeurs sont 20 % des clients mais 35 % de l'erreur totale ; les plus gros écarts individuels sont 11 non-fumeurs sous-estimés de 5 000 à 19 000 $.
- **Importance par permutation** (hausse de la MAE) : fumeur 6 642 $, âge 2 567 $, IMC 1 484 $, enfants 83 $, région 24 $, sexe ≈ 0.
- **SHAP** : `smoker_yes` et `smoker_x_bmi` se lisent ensemble ; l'âge vient ensuite.
- **MLflow** : 8 runs (4 modèles × 2 jeux de features) dans `mlflow.db`.
- **Application Streamlit** : formulaire client, prédiction en $, fourchette indicative (± MAE du segment) et contribution de chaque variable.

## Reproductibilité

Seed fixe : `42`. Pillow est limité à `< 12` dans `requirements.txt` car `ydata-profiling` plante avec Pillow 12 ou plus.

## Données

Kaggle, « Medical Cost Personal Datasets » : voir la page du jeu de données pour la licence.
