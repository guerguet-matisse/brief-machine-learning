"""Bonus : application Streamlit « Prédiction » des charges d'assurance.

    streamlit run app_prediction.py
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.inspection import permutation_importance

import preprocessing  # noqa: F401  (nécessaire pour charger le pipeline)
from preprocessing import SEED, load_data, split_data

MODEL_PATH = "models/best_model.joblib"
# Erreur moyenne (MAE) mesurée sur le test, par statut fumeur (RAPPORT_semaine3.md, section 4)
MARGE = {"yes": 4_450, "no": 2_100}
NOMS = {"age": "Âge", "bmi": "IMC", "children": "Enfants", "smoker_x_bmi": "Fumeur × IMC", "sex_male": "Sexe (homme)",
        "smoker_yes": "Fumeur", "region_northwest": "Région nord-ouest", "region_southeast": "Région sud-est",
        "region_southwest": "Région sud-ouest"}
usd = lambda v: f"{v:,.0f}".replace(",", " ") + " $"

st.set_page_config(page_title="Prédiction des charges", page_icon="💊", layout="centered")


@st.cache_resource
def charger():
    modele = joblib.load(MODEL_PATH)
    X_train, *_ = split_data(load_data())
    moyenne = modele.named_steps["prep"].transform(X_train).mean()
    return modele, moyenne, float(modele.predict(X_train).mean())


try:
    modele, moyenne_train, base = charger()
except FileNotFoundError:
    st.error("Modèle introuvable. Lancer d'abord `python train_model.py`.")
    st.stop()

VARIABLES = {"smoker": "Fumeur", "age": "Âge", "bmi": "IMC", "children": "Enfants", "region": "Région", "sex": "Sexe"}


@st.cache_data
def importance():
    _, X_test, _, y_test = split_data(load_data())
    r = permutation_importance(modele, X_test, y_test, scoring="neg_mean_absolute_error", n_repeats=30, random_state=SEED)
    return pd.Series(r.importances_mean, index=[VARIABLES[c] for c in X_test.columns]).sort_values()


def effets():
    """Effets en $ par unité réelle (les coefficients du modèle portent sur des variables standardisées)."""
    coef = pd.Series(modele.named_steps["model"].coef_, index=modele.named_steps["prep"].get_feature_names_out())
    ech = modele.named_steps["prep"].named_steps["columns"].named_transformers_["num"].named_steps["scaler"].scale_
    ech = pd.Series(ech, index=["age", "bmi", "children", "smoker_x_bmi"])
    return coef, ech


def page_explication():
    st.title("Comprendre le modèle")
    st.subheader("Variables les plus importantes")
    st.caption("Hausse de l'erreur moyenne ($) quand la colonne est mélangée au hasard sur le jeu de test : plus la barre est longue, plus le modèle en dépend.")
    st.bar_chart(importance(), horizontal=True)

    coef, ech = effets()
    st.subheader("Effet de chaque variable sur la charge annuelle")
    st.caption("Effet moyen en $, toutes choses égales par ailleurs.")
    tableau = pd.DataFrame({
        "Variable": ["Âge (par année)", "Enfants (par enfant)", "IMC chez un non-fumeur (par point)", "Homme (vs femme)",
                     "Région nord-ouest (vs nord-est)", "Région sud-est (vs nord-est)", "Région sud-ouest (vs nord-est)"],
        "Effet": [coef["age"] / ech["age"], coef["children"] / ech["children"], coef["bmi"] / ech["bmi"], coef["sex_male"],
                  coef["region_northwest"], coef["region_southeast"], coef["region_southwest"]]})
    tableau["Effet"] = tableau["Effet"].map(lambda v: ("+" if v > 0 else "−") + usd(abs(v)))
    st.dataframe(tableau, hide_index=True, width="stretch")
    pente = coef["smoker_x_bmi"] / ech["smoker_x_bmi"]
    st.markdown("**Fumer ajoute un surcoût qui dépend de l'IMC** (interaction fumeur × IMC) :")
    cols = st.columns(3)
    for col, imc in zip(cols, (22, 30, 38)):
        col.metric(f"IMC {imc}", "+" + usd(coef["smoker_yes"] + pente * imc))
    st.caption(f"Un point d'IMC coûte environ {usd(coef['bmi'] / ech['bmi'] + pente)} de plus chez un fumeur, contre {usd(coef['bmi'] / ech['bmi'])} chez un non-fumeur.")

    st.subheader("Limites")
    st.markdown(
        "- **Marge d'erreur** : environ ± 2 100 $ pour un non-fumeur et ± 4 450 $ pour un fumeur (erreur moyenne sur le test).\n"
        "- **Fumeurs** : 20 % des assurés mais 35 % de l'erreur totale ; ne pas fixer seul un tarif.\n"
        "- **Cas extrêmes** : quelques non-fumeurs sont sous-estimés de 5 000 à 19 000 $, non expliqués par les variables disponibles.\n"
        "- **Hypothèses** : la relation n'est pas parfaitement linéaire et les erreurs ne sont pas normales ; les intervalles de confiance théoriques ne sont pas fiables.\n"
        "- **Données** : 1 337 assurés (55 fumeurs dans le test) : les erreurs par segment sont indicatives.")


page = st.sidebar.radio("Page", ["Prédiction", "Explication du modèle"])
if page == "Explication du modèle":
    page_explication()
    st.stop()

st.title("Prédiction des charges d'assurance")
st.caption("Régression linéaire + fumeur × IMC. Estimation indicative, pas un tarif.")

with st.form("client"):
    c1, c2 = st.columns(2)
    age = c1.number_input("Âge", 18, 100, 40)
    bmi = c2.number_input("IMC", 10.0, 70.0, 28.0, step=0.1)
    sex = c1.selectbox("Sexe", ["female", "male"], format_func=lambda v: {"female": "Femme", "male": "Homme"}[v])
    children = c2.number_input("Enfants à charge", 0, 10, 0)
    smoker = c1.selectbox("Fumeur", ["no", "yes"], format_func=lambda v: {"no": "Non", "yes": "Oui"}[v])
    region = c2.selectbox("Région", ["northeast", "northwest", "southeast", "southwest"],
                          format_func=lambda v: {"northeast": "Nord-est", "northwest": "Nord-ouest",
                                                 "southeast": "Sud-est", "southwest": "Sud-ouest"}[v])
    ok = st.form_submit_button("Prédire", type="primary")

if ok:
    client = pd.DataFrame([{"age": age, "sex": sex, "bmi": bmi, "children": children, "smoker": smoker, "region": region}])
    prediction = max(float(modele.predict(client)[0]), 0.0)
    marge = MARGE[smoker]
    st.metric("Charges annuelles prédites", usd(prediction))
    st.write(f"Fourchette indicative : **{usd(max(prediction - marge, 0))}** à **{usd(prediction + marge)}** "
             f"(± l'erreur moyenne observée sur le test pour les {'fumeurs' if smoker == 'yes' else 'non-fumeurs'}).")

    x = modele.named_steps["prep"].transform(client).iloc[0]
    contrib = ((x - moyenne_train) * modele.named_steps["model"].coef_).rename(index=NOMS)
    st.subheader("Ce qui pousse la prédiction")
    st.caption(f"Par rapport au client moyen (prédiction moyenne : {usd(base)}). Fumeur et Fumeur × IMC décrivent le même effet : à lire ensemble.")
    st.bar_chart(contrib.sort_values(), horizontal=True)
    st.caption("Barre à droite : augmente la charge ; à gauche : la diminue (en $).")
