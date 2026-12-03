"""Génère un rapport d'exploration automatique (ydata-profiling) à partir de data/insurance.csv.

Usage :
    python generate_report.py
Sortie :
    reports/rapport_eda_ydata.html
"""
from pathlib import Path

import pandas as pd
from ydata_profiling import ProfileReport

DATA_PATH = Path("data/insurance.csv")
OUT_PATH = Path("reports/rapport_eda_ydata.html")


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    OUT_PATH.parent.mkdir(exist_ok=True)

    profil = ProfileReport(
        df,
        title="Insurance : rapport d'exploration automatique",
        explorative=True,
        # Pearson/Spearman : les relations non linéaires (ex. bmi x smoker) restent à voir dans le notebook
        correlations={"pearson": {"calculate": True}, "spearman": {"calculate": True},
                      "kendall": {"calculate": False}},
    )
    profil.to_file(OUT_PATH)
    print(f"Rapport enregistré : {OUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
