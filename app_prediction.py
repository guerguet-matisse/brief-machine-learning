"""Bonus : application Streamlit « Prédiction » des charges d'assurance.

    streamlit run app_prediction.py
"""
import joblib
import pandas as pd
import streamlit as st

import preprocessing  # noqa: F401  (nécessaire pour charger le pipeline)
from preprocessing import load_data, split_data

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
