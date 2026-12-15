<div align="center">

# Prédiction des charges d'assurance santé

**Estimer le coût médical annuel d'un assuré à partir de son profil**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-application-FF4B4B?logo=streamlit&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-suivi-0194E2)

Équipe : Alex, Mauro et Matisse Guerguet

</div>

---

## Résumé

Ce projet construit un modèle de régression qui prédit les **charges médicales annuelles** (en dollars) d'un assuré à partir de six informations : âge, sexe, IMC, nombre d'enfants, statut fumeur et région.

| Erreur moyenne | Qualité de prédiction | Facteur déterminant |
|:---:|:---:|:---:|
| **2 594 $** par assuré<br>(20 % de la charge moyenne) | **R² = 0,894**<br>sur des assurés jamais vus | **Le tabac**<br>× 3,8 sur le coût moyen |

**Conclusion** : un modèle simple et explicable suffit. La régression linéaire, enrichie d'une interaction *fumeur × IMC*, réduit l'erreur de 29 % par rapport au modèle de base, et les modèles régularisés n'apportent rien de plus.

## Sommaire

1. [Contexte et données](#1-contexte-et-données)
2. [Principaux enseignements](#2-principaux-enseignements)
3. [Méthode](#3-méthode)
4. [Résultats](#4-résultats)
5. [Fiabilité et limites](#5-fiabilité-et-limites)
6. [Recommandations](#6-recommandations)
7. [Utilisation](#7-utilisation)
8. [Parcours du projet](#8-parcours-du-projet)
9. [Organisation du dépôt](#9-organisation-du-dépôt)

---

## 1. Contexte et données

Jeu de données public Kaggle « Medical Cost Personal Datasets » : **1 338 assurés**, **1 337 après suppression d'un doublon**, aucune valeur manquante, 20,5 % de fumeurs.

| Variable | Type | Description |
|---|---|---|
| `age` | numérique | Âge de l'assuré |
| `sex` | catégorielle | Sexe (femme / homme) |
| `bmi` | numérique | Indice de masse corporelle (IMC) |
| `children` | numérique | Nombre d'enfants à charge |
| `smoker` | catégorielle | Fumeur (oui / non) |
| `region` | catégorielle | Région d'habitation (4 régions des États-Unis) |
| **`charges`** | **cible** | **Coût médical annuel facturé ($)** |

## 2. Principaux enseignements

- **Le tabac explique l'essentiel du coût** : 32 050 $ par an en moyenne pour un fumeur (médiane 34 456 $), contre 8 441 $ pour un non-fumeur (médiane 7 346 $).
- **L'IMC ne pèse que chez les fumeurs** : un fumeur obèse coûte 41 558 $ en moyenne (médiane 40 904 $), contre 21 363 $ (médiane 20 167 $) pour un fumeur non obèse. Chez les non-fumeurs, la corrélation entre IMC et coût est de 0,08.
- **Sexe, région et enfants** ont un effet faible ou nul.
- **La cible est asymétrique** (coefficient de 1,52) : quelques assurés très coûteux tirent la moyenne vers le haut, d'où la présence des médianes à côté des moyennes.

![Charges selon le statut fumeur](figures/04_charges_vs_smoker.png)

## 3. Méthode

```
Données brutes ─► Nettoyage ─► Découpage 80/20 ─► Pipeline scikit-learn ─► Validation croisée ─► Modèle sauvegardé
 1 338 lignes     1 doublon    stratifié sur le     imputation, encodage,    GridSearchCV,          models/
                  retiré       statut fumeur        mise à l'échelle,        5 plis, sur le train   best_model.joblib
                                                    fumeur × IMC, régression
```

| Étape | Choix | Justification |
|---|---|---|
| Découpage | 80 % train (1 069) / 20 % test (268), seed 42, stratifié sur `smoker` | Même proportion de fumeurs (20,5 %) dans les deux jeux |
| Valeurs manquantes | Imputation par la médiane (numériques) ou la valeur la plus fréquente (catégorielles) | Aucune valeur manquante ici ; sécurité si les données changent |
| Encodage | `OneHotEncoder(drop="first")` | Évite la redondance entre colonnes en régression linéaire |
| Mise à l'échelle | `StandardScaler` | Nécessaire pour Ridge et Lasso, et pour comparer les coefficients |
| Nouvelle variable | `smoker × bmi` | L'IMC n'agit que chez les fumeurs (voir section 2) |
| Validation | `GridSearchCV`, 5 plis, critère MAE | Le test n'est utilisé qu'une fois, après le choix du modèle |
| Modèles comparés | Régression linéaire, Ridge, Lasso, ElasticNet | `alpha` de 0,001 à 100 ; `l1_ratio` de 0,1 à 0,9 pour ElasticNet |

Tout est appris sur le train uniquement, à l'intérieur d'un `Pipeline` : aucune fuite de données. Le modèle sauvegardé accepte directement des données brutes.

## 4. Résultats

Évaluation sur 268 assurés mis de côté et jamais utilisés pour le réglage.

| Modèle | MAE (validation croisée) | MAE (test) | RMSE (test) | R² (test) |
|---|---:|---:|---:|---:|
| Naïf : toujours la moyenne | : | 9 081 $ | 12 013 $ | −0,001 |
| Régression linéaire, variables de base | 4 393 $ | 3 593 $ | 5 087 $ | 0,820 |
| Ridge / Lasso / ElasticNet, variables de base | 4 393 $ | 3 593 $ | 5 087 $ | 0,820 |
| **Régression linéaire + fumeur × IMC (retenu)** | **3 133 $** | **2 594 $** | **3 906 $** | **0,894** |
| Ridge / Lasso / ElasticNet + fumeur × IMC | 3 133 $ | 2 584 à 2 594 $ | 3 898 à 3 906 $ | 0,894 à 0,895 |

*MAE : erreur moyenne en dollars. RMSE : erreur qui pénalise davantage les gros écarts. R² : part de la variation des charges expliquée par le modèle (1 = parfait).*

**Choix du modèle** : à performance égale, la régression linéaire est la plus simple et la plus lisible. Le meilleur `alpha` est le plus petit de la grille (0,001), donc la régularisation n'aide pas : avec 1 069 assurés pour 9 variables, le modèle ne sur-apprend pas. L'avance de 10 $ d'ElasticNet sur le test est du bruit (l'écart entre plis est de 233 $).

![Comparaison des modèles](figures/semaine3/02_comparaison_modeles.png)

**Importance des variables** (hausse de l'erreur quand la colonne est mélangée) : fumeur 6 642 $, âge 2 567 $, IMC 1 484 $, enfants 83 $, région 24 $, sexe ≈ 0.

![Importance des variables](figures/semaine3/06_importance_permutation.png)

## 5. Fiabilité et limites

| Segment (jeu de test) | Assurés | Erreur moyenne |
|---|---:|---:|
| Non-fumeur, IMC < 30 | 116 | 2 049 $ |
| Non-fumeur, IMC ≥ 30 | 97 | 2 197 $ |
| Fumeur, IMC < 30 | 25 | 4 527 $ |
| Fumeur, IMC ≥ 30 | 30 | 4 372 $ |

- **Fumeurs** : 20 % des assurés mais 35 % de l'erreur totale. L'erreur y est environ deux fois plus forte, dans les deux sens.
- **Cas extrêmes** : 11 non-fumeurs sont sous-estimés de 5 000 à 19 000 $. Ce sont les plus gros écarts individuels, et les variables disponibles ne les expliquent pas.
- **Taille des données** : 1 337 assurés, dont 55 fumeurs dans le jeu de test. Les erreurs par segment sont indicatives.
- **Hypothèses de la régression** : les résidus ne sont pas normaux et le test RESET rejette la linéarité parfaite de la relation. Les intervalles de confiance théoriques ne sont pas fiables ; la fourchette de l'application repose sur l'erreur observée.
- **Cible logarithmique** : testée et écartée, elle dégrade le résultat (R² 0,566).

## 6. Recommandations

1. **Usage** : estimer un ordre de grandeur du coût annuel d'un profil, avec une marge d'environ ± 2 100 $ pour un non-fumeur et ± 4 450 $ pour un fumeur.
2. **Précaution** : ne pas fixer seul le tarif d'un assuré fumeur, où l'incertitude est la plus forte.
3. **Qualité des données** : le statut fumeur est la variable décisive ; il doit être renseigné de façon fiable.
4. **Amélioration** : tester un modèle non linéaire (arbres, boosting) pour mieux capter les interactions chez les fumeurs, et enrichir les données (antécédents, historique de soins) pour expliquer les cas extrêmes.

## 7. Utilisation

**Installation**
```bash
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux : source .venv/bin/activate
pip install -r requirements.txt
```

**Prédire**
```bash
python predict.py --age 45 --sex male --bmi 32.5 --children 2 --smoker yes --region southeast
# Charges prédites : 36 128 $

python predict.py --csv clients.csv --out predictions.csv    # colonnes : age,sex,bmi,children,smoker,region
streamlit run app_prediction.py                              # interface web : page Prédiction et page Explication
```
Le script contrôle les valeurs saisies (sexe, région, bornes d'âge et d'IMC). Le fichier `.joblib` doit être rechargé avec la même version majeure de scikit-learn.

**Reproduire l'analyse**

| Étape | Commande |
|---|---|
| Entraîner, comparer et sauvegarder le modèle | `python train_model.py` |
| Suivi des expériences (MLflow) | `python track_mlflow.py`, puis `mlflow ui --backend-store-uri sqlite:///mlflow.db` |
| Analyse exploratoire | `jupyter lab`, puis `01_EDA_insurance.ipynb` |
| Rapport automatique | `python generate_report.py` |
| Dashboard d'exploration | `streamlit run app_exploration.py` |

## 8. Parcours du projet

| Semaine | Travail | Livrables | Résultat clé |
|---|---|---|---|
| 1 | Exploration des données | `01_EDA_insurance.ipynb`, `rapport_eda_ydata.html`, `figures/` | Le tabac et son interaction avec l'IMC expliquent l'essentiel du coût |
| 2 | Préparation et modèle de référence | `02_Preparation_donnees.ipynb`, `02c_Baseline_regression_lineaire.ipynb`, `preprocessing.py` | Régression linéaire de base : MAE 3 593 $, R² 0,820. Une cible en logarithme dégrade le résultat (R² 0,566) |
| 3 | Pipeline, optimisation, mise en service | `04_Pipeline_et_validation.ipynb`, `05_Residus_et_importance.ipynb`, `train_model.py`, `predict.py`, `app_prediction.py` | Modèle retenu : MAE 2 594 $, R² 0,894 sur le jeu de test |

## 9. Organisation du dépôt

```
brief-machine-learning/
│
├── data/
│   └── insurance.csv                   données brutes
│
├── notebooks (à exécuter dans l'ordre)
│   ├── 01_EDA_insurance.ipynb              1. exploration des données
│   ├── 02_Preparation_donnees.ipynb        2. préparation
│   ├── 02c_Baseline_regression_lineaire.ipynb   3. modèle de référence
│   ├── 04_Pipeline_et_validation.ipynb     4. pipeline, GridSearchCV, comparaison
│   └── 05_Residus_et_importance.ipynb      5. résidus, importance, SHAP
│
├── code
│   ├── preprocessing.py                chargement, découpage, pipeline de préparation
│   ├── train_model.py                  entraînement et sauvegarde du meilleur modèle
│   ├── predict.py                      prédiction en ligne de commande
│   ├── track_mlflow.py                 suivi des expériences (MLflow)
│   ├── app_prediction.py               application Streamlit de prédiction
│   ├── app_exploration.py              application Streamlit d'exploration
│   └── generate_report.py              rapport d'exploration automatique
│
├── models/
│   └── best_model.joblib               pipeline final (préparation + régression)
│
├── reports/
│   ├── resultats_semaine3.json         métriques de tous les modèles
│   └── rapport_eda_ydata.html          rapport d'exploration automatique
│
├── figures/                            graphiques (exploration, semaines 2 et 3)
├── presentations/                      présentations PDF des semaines 1, 2 et 3
├── RAPPORT_semaine3.md                 rapport de résultats détaillé
├── requirements.txt                    dépendances
└── README.md
```

Seed fixe : `42`. Montants en dollars américains ($).
