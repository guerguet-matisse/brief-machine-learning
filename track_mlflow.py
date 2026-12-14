"""Bonus semaine 3 : suivi des expériences avec MLflow.

    python track_mlflow.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db     # puis ouvrir http://127.0.0.1:5000

Réutilise la grille de `train_model.py` : un « run » par modèle (paramètres, métriques CV et test, pipeline).
"""
import mlflow
import mlflow.sklearn
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

from preprocessing import SEED, build_preprocessor, load_data, split_data
from train_model import MODELES, SCORING, metrics

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("charges_assurance")


def main():
    X_train, X_test, y_train, y_test = split_data(load_data())
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for feats, label in [((), "base"), (("smoker_x_bmi",), "smoker_x_bmi")]:
        for nom, (modele, grille) in MODELES.items():
            gs = GridSearchCV(Pipeline([("prep", build_preprocessor(feats)), ("model", modele)]), grille,
                              cv=cv, scoring=SCORING, refit="mae", n_jobs=-1).fit(X_train, y_train)
            i = gs.best_index_
            with mlflow.start_run(run_name=f"{nom} | {label}"):
                mlflow.set_tags({"modele": nom, "features": label})
                mlflow.log_params({"seed": SEED, "cv_plis": 5, **{k.replace("model__", ""): float(v) for k, v in gs.best_params_.items()}})
                mlflow.log_metrics({"cv_MAE": -gs.cv_results_["mean_test_mae"][i], "cv_R2": gs.cv_results_["mean_test_r2"][i],
                                    **{f"test_{k.replace('²', '2')}": v for k, v in metrics(y_test, gs.predict(X_test)).items()}})
                mlflow.sklearn.log_model(gs.best_estimator_, name="pipeline", serialization_format="cloudpickle")  # modèle à nous : pickle de confiance
            print(f"{nom:17s} {label:13s} run enregistré")


if __name__ == "__main__":
    main()
