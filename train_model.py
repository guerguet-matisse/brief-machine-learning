"""Semaine 3 : validation croisée, GridSearchCV, comparaison finale, sauvegarde du meilleur pipeline.

    python train_model.py

Sorties : models/best_model.joblib, reports/resultats_semaine3.json
Le test n'est utilisé qu'une fois, à la fin, pour évaluer chaque modèle déjà choisi sur le train.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

from preprocessing import SEED, build_preprocessor, load_data, split_data

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
REPORT_PATH = ROOT / "reports" / "resultats_semaine3.json"
ALPHAS = np.logspace(-3, 2, 11)  # 0,001 -> 100
SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}

MODELES = {
    "LinearRegression": (LinearRegression(), {}),
    "Ridge": (Ridge(), {"model__alpha": ALPHAS}),
    "Lasso": (Lasso(max_iter=20000), {"model__alpha": ALPHAS}),
    "ElasticNet": (ElasticNet(max_iter=20000), {"model__alpha": ALPHAS, "model__l1_ratio": [0.1, 0.5, 0.9]}),
}


def metrics(y, pred):
    return {"MAE": mean_absolute_error(y, pred), "RMSE": mean_squared_error(y, pred) ** 0.5, "R2": r2_score(y, pred)}


def main():
    X_train, X_test, y_train, y_test = split_data(load_data())
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    lignes, meilleurs = [], {}

    naif = Pipeline([("prep", build_preprocessor()), ("model", DummyRegressor(strategy="mean"))]).fit(X_train, y_train)
    lignes.append({"modele": "Naïf (moyenne)", "features": "base", "params": {}, "cv_MAE": None, "cv_R2": None,
                   **{f"test_{k}": v for k, v in metrics(y_test, naif.predict(X_test)).items()}})

    for feats, nom_feats in [((), "base"), (("smoker_x_bmi",), "+ smoker×bmi")]:
        for nom, (modele, grille) in MODELES.items():
            pipe = Pipeline([("prep", build_preprocessor(feats)), ("model", modele)])
            gs = GridSearchCV(pipe, grille or {}, cv=cv, scoring=SCORING, refit="mae", n_jobs=-1)
            gs.fit(X_train, y_train)  # recherche sur le train uniquement
            i = gs.best_index_
            ligne = {
                "modele": nom, "features": nom_feats,
                "params": {k.replace("model__", ""): float(v) for k, v in gs.best_params_.items()},
                "cv_MAE": -gs.cv_results_["mean_test_mae"][i], "cv_MAE_std": gs.cv_results_["std_test_mae"][i],
                "cv_R2": gs.cv_results_["mean_test_r2"][i], "cv_R2_std": gs.cv_results_["std_test_r2"][i],
                **{f"test_{k}": v for k, v in metrics(y_test, gs.predict(X_test)).items()},
            }
            lignes.append(ligne)
            meilleurs[(nom, nom_feats)] = gs.best_estimator_

    df = pd.DataFrame(lignes)
    # Choix du modèle sur la validation croisée (jamais sur le test)
    cand = df.dropna(subset=["cv_MAE"])
    best = cand.loc[cand["cv_MAE"].idxmin()]
    # À score quasi égal (écart < 1 écart-type), on préfère le plus simple : voir rapport
    modele_final = meilleurs[(best["modele"], best["features"])]
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(modele_final, MODEL_PATH)

    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps({
        "seed": SEED, "cv": "KFold(5, shuffle, seed=42) sur le train", "n_train": len(X_train), "n_test": len(X_test),
        "alphas": [float(a) for a in ALPHAS], "choisi": {"modele": best["modele"], "features": best["features"], "params": best["params"]},
        "tableau": lignes,
    }, indent=1, ensure_ascii=False, default=float), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(df[["modele", "features", "params", "cv_MAE", "cv_R2", "test_MAE", "test_RMSE", "test_R2"]].round(3).to_string(index=False))
    print(f"\nModèle sauvegardé : {MODEL_PATH.name} -> {best['modele']} ({best['features']}) {best['params']}")


if __name__ == "__main__":
    main()
