# Rapport de résultats : semaine 3 (pipeline final et validation)

## 1. Objectif et protocole
Choisir et figer le meilleur modèle de régression linéaire pour prédire `charges` ($), puis le sauvegarder et le rendre utilisable.

- **Données** : 1 337 lignes (1 doublon retiré), split 80/20 stratifié sur `smoker`, seed 42 : 1 069 train / 268 test.
- **Pipeline** : `Pipeline([prep, model])`, où `prep` = ajout de features, imputation, `OneHotEncoder(drop="first")`, `StandardScaler`. Tout est appris sur le train uniquement.
- **Validation** : `GridSearchCV`, `KFold(5, shuffle, seed 42)` **sur le train**. Critère de choix : MAE moyenne en validation croisée.
- **Grille** : `alpha` de 0,001 à 100 (11 valeurs, échelle log) pour Ridge, Lasso et ElasticNet ; `l1_ratio` ∈ {0,1 ; 0,5 ; 0,9} pour ElasticNet.
- **Test** : utilisé une seule fois, après le choix, pour mesurer la performance finale.

## 2. Résultats

| Modèle | Features | Meilleurs hyperparamètres | MAE CV | R² CV | MAE test | RMSE test | R² test |
|---|---|---|---|---|---|---|---|
| Naïf (moyenne) | base | : | : | : | 9 081 $ | 12 013 $ | −0,001 |
| LinearRegression | base | : | 4 393 $ | 0,722 | 3 593 $ | 5 087 $ | 0,820 |
| Ridge | base | alpha = 0,001 | 4 393 $ | 0,722 | 3 593 $ | 5 087 $ | 0,820 |
| Lasso | base | alpha = 0,001 | 4 393 $ | 0,722 | 3 593 $ | 5 087 $ | 0,820 |
| ElasticNet | base | alpha = 0,001 ; l1 = 0,9 | 4 394 $ | 0,722 | 3 594 $ | 5 087 $ | 0,820 |
| **LinearRegression** | **+ smoker×bmi** | : | **3 133 $** | **0,819** | **2 594 $** | **3 906 $** | **0,894** |
| Ridge | + smoker×bmi | alpha = 0,001 | 3 133 $ | 0,819 | 2 594 $ | 3 906 $ | 0,894 |
| Lasso | + smoker×bmi | alpha = 0,001 | 3 133 $ | 0,819 | 2 594 $ | 3 906 $ | 0,894 |
| ElasticNet | + smoker×bmi | alpha = 0,001 ; l1 = 0,9 | 3 133 $ | 0,819 | 2 584 $ | 3 898 $ | 0,895 |

### Points forts et points faibles

| Modèle | Points forts | Points faibles |
|---|---|---|
| Naïf (moyenne) | Référence de comparaison | Aucune capacité de prédiction (R² ≈ 0) |
| Régression linéaire (base) | Simple, coefficients lisibles | Ne voit pas que l'IMC n'agit que chez les fumeurs (MAE test 3 593 $) |
| Ridge | Stable si les variables sont corrélées | Aucun gain ici : le meilleur `alpha` est le plus petit de la grille |
| Lasso | Peut éliminer des variables inutiles | N'en élimine aucune ici ; aucun gain |
| ElasticNet | Combine Ridge et Lasso | Deux réglages (`alpha`, `l1_ratio`) pour 10 $ de gain, soit du bruit |
| **Régression linéaire + fumeur × IMC (retenu)** | Meilleure erreur en validation croisée, aucun réglage, entièrement explicable | Relation non parfaitement linéaire ; erreur forte chez les fumeurs |
| Ridge / Lasso / ElasticNet + fumeur × IMC | Mêmes performances que le retenu | Complexité inutile ; aucun gain mesurable |

Écart-type de la MAE entre les 5 plis : ≈ 357 $ (base) et ≈ 233 $ (avec `smoker×bmi`).

## 3. Ce que montrent les résultats
1. **La feature `smoker × bmi` est le seul levier réel** : MAE CV de 4 393 $ à 3 133 $ (−29 %), R² test de 0,820 à 0,894. Elle traduit ce que montrait l'EDA : l'IMC n'augmente les charges que chez les fumeurs.
2. **La régularisation n'apporte rien ici** : le meilleur `alpha` est la plus petite valeur de la grille (0,001), c'est-à-dire pratiquement pas de pénalité. Avec 1 069 lignes et 8 à 9 colonnes, le modèle ne sur-apprend pas ; Ridge, Lasso et ElasticNet donnent les mêmes scores que la régression linéaire simple.
3. **ElasticNet « gagne » de 10 $ sur le test** (2 584 $ contre 2 594 $) : cet écart est très inférieur à l'écart-type entre plis (233 $), donc c'est du bruit, pas une amélioration.
4. **Pas de sur-apprentissage visible** : le R² test (0,894) est proche du R² CV (0,819) ; le test est même un peu meilleur, ce qui reflète la composition de ce découpage (268 lignes) plus que le modèle.
5. **Hypothèses de la régression** (notebook 05, sur le train) : la **linéarité est rejetée** (test RESET, p < 0,001) ; le test de Breusch-Pagan ne rejette pas la variance constante (p = 0,39), mais le test de Levene montre que fumeurs et non-fumeurs n'ont pas la même dispersion d'erreur (p < 0,001). Les prédictions restent utilisables ; les tests statistiques classiques (p-valeurs, intervalles de confiance) de la régression ne sont pas fiables.

## 4. Modèle retenu
**`LinearRegression` + `smoker × bmi`**, car à performance équivalente c'est le plus simple et le plus lisible (aucun hyperparamètre, coefficients interprétables).

- Test : **MAE 2 594 $** (20,0 % de la charge moyenne du test, 12 973 $), RMSE 3 906 $, R² 0,894.
- Référence : le modèle naïf se trompe de 9 081 $ en moyenne (70 %) ; la baseline de la semaine 2 de 3 593 $ (28 %).
- Aucune prédiction négative sur le test (3 avec la baseline).

Erreur par segment sur le test (erreur = réel − prédit ; positif = sous-estimation) :

| Segment | n | MAE | Biais |
|---|---|---|---|
| Non-fumeur, IMC < 30 | 116 | 2 049 $ | −796 $ |
| Non-fumeur, IMC ≥ 30 | 97 | 2 197 $ | −760 $ |
| Fumeur, IMC < 30 | 25 | 4 527 $ | −1 194 $ |
| Fumeur, IMC ≥ 30 | 30 | 4 372 $ | +1 804 $ |

L'erreur par client est environ deux fois plus forte chez les fumeurs (20 % des clients, 35 % de l'erreur totale), mais nettement plus faible qu'avec la baseline (9 481 $ et 7 378 $ pour les deux groupes de fumeurs). Les plus gros écarts individuels sont pourtant des non-fumeurs : 11 d'entre eux sont sous-estimés de 5 000 à 19 000 $ (détail dans le notebook 05).

## 5. Recommandation métier
- Utiliser ce modèle pour **estimer un ordre de grandeur de la charge annuelle**, avec une marge d'environ ± 2 600 $ pour un non-fumeur et ± 4 500 $ pour un fumeur (MAE par segment).
- Le **statut fumeur** est de loin le facteur dominant ; il doit être renseigné de façon fiable.
- À éviter : s'en servir seul pour fixer le prix individuel d'un client fumeur, l'incertitude y est la plus forte.

## 6. Limites
- Jeu de données de 1 337 personnes, seulement 55 fumeurs dans le test : les erreurs par segment sont peu précises.
- Une seule coupe train/test ; la validation croisée donne l'ordre de grandeur de la variabilité (écart-type de la MAE ≈ 233 $).
- Hypothèse linéaire : un modèle non linéaire (arbres, boosting) pourrait mieux capter les interactions, hors périmètre de ce brief.
- Les coefficients des variables numériques sont exprimés par écart-type (variables standardisées), pas par année ou par point d'IMC.

## 7. Reproduire
```bash
python train_model.py     # grille, comparaison, sauvegarde de models/best_model.joblib et reports/resultats_semaine3.json
python predict.py --age 45 --sex male --bmi 32.5 --children 2 --smoker yes --region southeast
```
Versions utilisées : scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, joblib 1.6.0. Le fichier `.joblib` doit être rechargé avec la même version majeure de scikit-learn.
