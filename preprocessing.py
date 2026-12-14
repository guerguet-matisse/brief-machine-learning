"""Préparation des données (semaine 2) : chargement, découpage, pipeline de prétraitement.

Utilisation par les autres membres du groupe :

    from preprocessing import load_data, split_data, build_preprocessor

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    prep = build_preprocessor()                  # ou build_preprocessor(extra_features=["smoker_x_bmi"])
    X_train_prep = prep.fit_transform(X_train)   # on apprend sur le train UNIQUEMENT
    X_test_prep = prep.transform(X_test)         # et on applique tel quel au test

Pour la suite (semaine 3), `prep` s'intègre directement dans un Pipeline scikit-learn :
    Pipeline([("prep", build_preprocessor()), ("model", Ridge())])
"""
from functools import partial
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).parent / "data" / "insurance.csv"
TARGET = "charges"
NUM_COLS = ["age", "bmi", "children"]
CAT_COLS = ["sex", "smoker", "region"]
NEW_FEATURES = ["smoker_x_bmi", "age2"]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Charge le CSV et supprime les doublons exacts (1 doublon dans ce jeu de données)."""
    return pd.read_csv(path).drop_duplicates().reset_index(drop=True)


def check_missing(df: pd.DataFrame) -> pd.Series:
    """Nombre de valeurs manquantes par colonne (0 partout dans ce jeu de données)."""
    return df.isna().sum()


def split_data(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    """Découpage train/test reproductible (seed fixe), stratifié sur `smoker` pour garder ~20 % de fumeurs partout."""
    X, y = df.drop(columns=TARGET), df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=X["smoker"])


def add_features(X: pd.DataFrame, features=NEW_FEATURES) -> pd.DataFrame:
    """Features du bonus (voir notebook 02, section 7) : `smoker_x_bmi` (fumeur x IMC) et `age2` (âge au carré)."""
    X = X.copy()
    if "smoker_x_bmi" in features:
        X["smoker_x_bmi"] = X["bmi"] * (X["smoker"] == "yes")
    if "age2" in features:
        X["age2"] = X["age"] ** 2
    return X


def _names_out(_, names, extra):
    """Noms de colonnes après ajout des features (fonction de module : nécessaire pour sauvegarder avec joblib)."""
    return list(names) + list(extra)


def build_preprocessor(extra_features=()) -> Pipeline:
    """Pipeline de préparation : [features] -> imputation -> mise à l'échelle (num) / encodage (cat).

    `extra_features` : liste de features à ajouter parmi NEW_FEATURES (vide par défaut).
    Recommandé : ["smoker_x_bmi"] (gain net) ; "age2" n'apporte presque rien (voir notebook 02).

    - Valeurs manquantes : médiane (numériques) et valeur la plus fréquente (catégorielles).
      Il n'y en a aucune ici : l'imputation est une sécurité si les données changent.
    - Numériques : StandardScaler (moyenne 0, écart-type 1), utile pour Ridge/Lasso et pour comparer les coefficients.
    - Catégorielles : OneHotEncoder avec drop="first" (évite la colinéarité des colonnes en régression linéaire)
      et handle_unknown="ignore" (une modalité inconnue au test ne fait pas planter le pipeline).
    """
    extra = list(extra_features)
    unknown = set(extra) - set(NEW_FEATURES)
    if unknown:
        raise ValueError(f"Features inconnues : {unknown}. Disponibles : {NEW_FEATURES}")
    num_cols = NUM_COLS + extra
    numeriques = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorielles = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])
    colonnes = ColumnTransformer(
        [("num", numeriques, num_cols), ("cat", categorielles, CAT_COLS)],
        verbose_feature_names_out=False,
    )
    if extra:
        features = FunctionTransformer(add_features, kw_args={"features": tuple(extra)},
                                       feature_names_out=partial(_names_out, extra=tuple(extra)))
    else:
        features = FunctionTransformer(feature_names_out="one-to-one")  # identité
    pipeline = Pipeline([("features", features), ("columns", colonnes)])
    return pipeline.set_output(transform="pandas")
