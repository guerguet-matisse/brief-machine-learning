"""Charge le pipeline sauvegardé et prédit les charges d'assurance.

Exemples :
    python predict.py --age 45 --sex male --bmi 32.5 --children 2 --smoker yes --region southeast
    python predict.py --csv nouveaux_clients.csv --out predictions.csv   # colonnes : age,sex,bmi,children,smoker,region
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

import preprocessing  # noqa: F401  (nécessaire pour désérialiser add_features)

MODEL_PATH = Path(__file__).parent / "models" / "best_model.joblib"
COLS = ["age", "sex", "bmi", "children", "smoker", "region"]
CHOIX = {"sex": {"male", "female"}, "smoker": {"yes", "no"}, "region": {"northeast", "northwest", "southeast", "southwest"}}


def load_model(path: Path = MODEL_PATH):
    if not path.exists():
        sys.exit(f"Modèle introuvable : {path}. Lancer d'abord `python train_model.py`.")
    return joblib.load(path)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    manquantes = [c for c in COLS if c not in df.columns]
    if manquantes:
        sys.exit(f"Colonnes manquantes : {manquantes}")
    df = df[COLS].copy()
    for col, ok in CHOIX.items():
        mauvais = set(df[col].astype(str)) - ok
        if mauvais:
            sys.exit(f"Valeurs invalides pour {col} : {mauvais}. Attendu : {sorted(ok)}")
    for col in ("age", "bmi", "children"):
        df[col] = pd.to_numeric(df[col], errors="raise")
    if not df["age"].between(0, 120).all() or not df["bmi"].between(10, 80).all() or (df["children"] < 0).any():
        sys.exit("Valeurs hors limites (age 0-120, bmi 10-80, children >= 0).")
    return df


def predict(df: pd.DataFrame, model=None) -> pd.Series:
    """Prédit en $ ; les valeurs négatives (rares) sont ramenées à 0."""
    model = model or load_model()
    return pd.Series(model.predict(validate(df)), index=df.index, name="charges_predites").clip(lower=0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv"), p.add_argument("--out")
    p.add_argument("--age", type=float), p.add_argument("--sex"), p.add_argument("--bmi", type=float)
    p.add_argument("--children", type=int), p.add_argument("--smoker"), p.add_argument("--region")
    a = p.parse_args()
    if a.csv:
        df = pd.read_csv(a.csv)
        df["charges_predites"] = predict(df).round(2)
        if a.out:
            df.to_csv(a.out, index=False)
            print(f"{len(df)} prédictions écrites dans {a.out}")
        else:
            print(df.to_string(index=False))
    else:
        valeurs = {c: getattr(a, c) for c in COLS}
        if any(v is None for v in valeurs.values()):
            p.error("Donner tous les champs (--age --sex --bmi --children --smoker --region) ou --csv.")
        print(f"Charges prédites : {predict(pd.DataFrame([valeurs])).iloc[0]:,.0f} $".replace(",", " "))


if __name__ == "__main__":
    main()
