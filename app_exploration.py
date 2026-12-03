"""Dashboard Streamlit « Exploration » : charges d'assurance.

Lancement :
    streamlit run app_exploration.py
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DATA_PATH = Path("data/insurance.csv")
COULEURS = {"Non-fumeur": "#2A6FB0", "Fumeur": "#E4572E"}
ORDRE_STATUT = list(COULEURS)
ORDRE_REGION = ["Nord-est", "Nord-ouest", "Sud-est", "Sud-ouest"]

LIBELLES = {
    "age": "Âge (années)",
    "bmi": "IMC",
    "children": "Nombre d'enfants",
    "charges": "Charges annuelles ($)",
    "Statut": "Statut fumeur",
    "Sexe": "Sexe",
    "Région": "Région",
}
NUMERIQUES = ["age", "bmi", "children", "charges"]
CATEGORIELLES = ["Statut", "Sexe", "Région"]

st.set_page_config(page_title="Exploration : charges d'assurance", page_icon="📊", layout="wide")


def fr(x: float, nd: int = 2) -> str:
    """Nombre au format français (virgule décimale)."""
    return f"{x:.{nd}f}".replace(".", ",")


def euro(x: float) -> str:
    return f"{x:,.0f} $".replace(",", " ")


@st.cache_data
def charger_donnees(chemin: Path) -> pd.DataFrame:
    df = pd.read_csv(chemin).drop_duplicates().reset_index(drop=True)
    df["Statut"] = df["smoker"].map({"yes": "Fumeur", "no": "Non-fumeur"})
    df["Sexe"] = df["sex"].map({"male": "Homme", "female": "Femme"})
    df["Région"] = df["region"].map({"northeast": "Nord-est", "northwest": "Nord-ouest",
                                     "southeast": "Sud-est", "southwest": "Sud-ouest"})
    return df


if not DATA_PATH.exists():
    st.error(f"Fichier introuvable : `{DATA_PATH}`. Place `insurance.csv` dans le dossier `data/`.")
    st.stop()

df = charger_donnees(DATA_PATH)

# ---------------------------------------------------------------- Filtres
st.sidebar.header("Filtres")
statuts = st.sidebar.multiselect("Statut fumeur", ORDRE_STATUT, default=ORDRE_STATUT)
sexes = st.sidebar.multiselect("Sexe", ["Femme", "Homme"], default=["Femme", "Homme"])
regions = st.sidebar.multiselect("Région", ORDRE_REGION, default=ORDRE_REGION)
age_min, age_max = st.sidebar.slider("Âge", int(df.age.min()), int(df.age.max()),
                                     (int(df.age.min()), int(df.age.max())))
bmi_min, bmi_max = st.sidebar.slider("IMC", float(df.bmi.min()), float(df.bmi.max()),
                                     (float(df.bmi.min()), float(df.bmi.max())), step=0.5)
enf_min, enf_max = st.sidebar.slider("Nombre d'enfants", int(df.children.min()), int(df.children.max()),
                                     (int(df.children.min()), int(df.children.max())))

masque = (
    df["Statut"].isin(statuts) & df["Sexe"].isin(sexes) & df["Région"].isin(regions)
    & df["age"].between(age_min, age_max) & df["bmi"].between(bmi_min, bmi_max)
    & df["children"].between(enf_min, enf_max)
)
d = df[masque]

st.title("📊 Exploration : charges d'assurance")
st.caption("Jeu de données Kaggle « insurance » : 1337 personnes après suppression d'un doublon. "
           "Modifie les filtres à gauche : tous les chiffres et graphiques se mettent à jour.")

if d.empty:
    st.warning("Aucune personne ne correspond à ces filtres. Élargis la sélection dans la barre latérale.")
    st.stop()

# ---------------------------------------------------------------- Indicateurs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Personnes", f"{len(d)}", help=f"sur {len(df)} au total")
c2.metric("Charges moyennes", euro(d["charges"].mean()))
c3.metric("Charges médianes", euro(d["charges"].median()))
c4.metric("Part de fumeurs", f"{fr(100 * (d['Statut'] == 'Fumeur').mean(), 1)} %")

onglets = st.tabs(["Distributions", "Charges selon une variable", "Corrélations", "Données"])

# ---------------------------------------------------------------- Distributions
with onglets[0]:
    col_a, col_b = st.columns([1, 3])
    with col_a:
        variable = st.selectbox("Variable", NUMERIQUES, format_func=LIBELLES.get, key="distrib_var")
        separer = st.checkbox("Séparer fumeurs / non-fumeurs", value=True)
        log = False
        if variable == "charges":
            log = st.checkbox("Transformation log : log(1 + charges)", value=False,
                              help="Réduit l'asymétrie de la cible (piste d'amélioration pour la modélisation).")
        nb_classes = st.slider("Nombre de classes", 5, 60, 30)

    dd = d.copy()
    champ = variable
    titre_x = LIBELLES[variable]
    if log:
        dd["log_charges"] = np.log1p(dd["charges"])
        champ, titre_x = "log_charges", "log(1 + charges)"

    graphique = alt.Chart(dd).mark_bar(opacity=0.7 if separer else 1, binSpacing=1).encode(
        x=alt.X(f"{champ}:Q", bin=alt.Bin(maxbins=nb_classes), title=titre_x),
        y=alt.Y("count():Q", title="Nombre de personnes", stack=None),
        color=(alt.Color("Statut:N", scale=alt.Scale(domain=ORDRE_STATUT, range=list(COULEURS.values())),
                         title="Statut") if separer else alt.value("#2A6FB0")),
        tooltip=[alt.Tooltip(f"{champ}:Q", bin=alt.Bin(maxbins=nb_classes), title=titre_x),
                 alt.Tooltip("count():Q", title="Personnes")],
    ).properties(height=420)

    with col_b:
        st.altair_chart(graphique, width="stretch")
    asym = dd[champ].skew()
    st.caption(f"**Comment lire** : chaque barre compte les personnes dont la valeur tombe dans la tranche. "
               f"Asymétrie (skewness) = **{fr(asym)}** : proche de 0, la distribution est symétrique ; "
               "au-delà de 1, elle a une longue queue vers les valeurs élevées.")

# ---------------------------------------------------------------- Charges vs variable
with onglets[1]:
    col_a, col_b = st.columns([1, 3])
    with col_a:
        x = st.selectbox("Variable en abscisse", ["age", "bmi", "children"] + CATEGORIELLES,
                         format_func=LIBELLES.get, key="relation_x")
        colorer = st.checkbox("Colorer selon le statut fumeur", value=True) if x != "Statut" else False
        echelle_log = st.checkbox("Échelle logarithmique sur les charges", value=False)
        tendance = False
        if x in ("age", "bmi"):
            tendance = st.checkbox("Afficher la droite de tendance", value=True)
        seuil = x == "bmi" and st.checkbox("Afficher le seuil d'obésité (IMC = 30)", value=True)

    echelle_y = alt.Scale(type="log") if echelle_log else alt.Scale(zero=True)
    y = alt.Y("charges:Q", title=LIBELLES["charges"], scale=echelle_y, axis=alt.Axis(format=",.0f"))
    couleur = (alt.Color("Statut:N", scale=alt.Scale(domain=ORDRE_STATUT, range=list(COULEURS.values())),
                         title="Statut") if colorer else alt.value("#2A6FB0"))

    if x in ("age", "bmi", "children"):
        base = alt.Chart(d).encode(x=alt.X(f"{x}:Q", title=LIBELLES[x], scale=alt.Scale(zero=False)), y=y)
        points = base.mark_circle(size=45, opacity=0.7).encode(
            color=couleur,
            tooltip=[alt.Tooltip("age:Q", title="Âge"), alt.Tooltip("bmi:Q", title="IMC", format=".1f"),
                     alt.Tooltip("children:Q", title="Enfants"), "Statut:N", "Sexe:N", "Région:N",
                     alt.Tooltip("charges:Q", title="Charges ($)", format=",.0f")])
        graphique = points
        if tendance:
            reg = alt.Chart(d).transform_regression(
                x, "charges", groupby=["Statut"] if colorer else []).mark_line(size=3).encode(
                x=f"{x}:Q", y="charges:Q",
                color=(alt.Color("Statut:N", scale=alt.Scale(domain=ORDRE_STATUT, range=list(COULEURS.values())))
                       if colorer else alt.value("#1B2A3A")))
            graphique = graphique + reg
        if seuil:
            graphique = graphique + alt.Chart(pd.DataFrame({"bmi": [30]})).mark_rule(
                strokeDash=[6, 4], color="grey", size=2).encode(x="bmi:Q")
    else:
        ordre = {"Statut": ORDRE_STATUT, "Sexe": ["Femme", "Homme"], "Région": ORDRE_REGION}[x]
        graphique = alt.Chart(d).mark_boxplot(size=40 if colorer else 60, extent=1.5).encode(
            x=alt.X(f"{x}:N", sort=ordre, title=LIBELLES[x], axis=alt.Axis(labelAngle=0)), y=y,
            color=(alt.Color("Statut:N", scale=alt.Scale(domain=ORDRE_STATUT, range=list(COULEURS.values())),
                             title="Statut") if colorer else alt.value("#9CC3E6")))
        if colorer:  # fumeurs et non-fumeurs côte à côte dans chaque groupe
            graphique = graphique.encode(xOffset=alt.XOffset("Statut:N", sort=ORDRE_STATUT))
    with col_b:
        st.altair_chart(graphique.properties(height=460), width="stretch")

    if x in ("age", "bmi", "children"):
        st.caption("**Comment lire** : chaque point est une personne. Survole un point pour voir ses caractéristiques. "
                   "Les droites de tendance montrent l'évolution moyenne des charges ; "
                   "des pentes très différentes entre fumeurs et non-fumeurs signalent une **interaction**.")
    else:
        st.caption("**Comment lire** : la boîte contient la moitié centrale des personnes, le trait central est la médiane, "
                   "les ronds sont des valeurs atypiques. Des boîtes à des niveaux très différents indiquent une variable influente.")
    st.markdown("**Charges moyennes par groupe**" if x in CATEGORIELLES else "**Résumé des charges**")
    if x in CATEGORIELLES:
        resume = d.groupby(x)["charges"].agg(Personnes="count", Moyenne="mean", Médiane="median").round(0)
        st.dataframe(resume, width="stretch")
    else:
        st.write(f"Corrélation {LIBELLES[x]} ↔ charges : **{fr(d[x].corr(d['charges']))}** (Pearson, sur la sélection)")

# ---------------------------------------------------------------- Corrélations
with onglets[2]:
    corr_df = d[NUMERIQUES].copy()
    corr_df["fumeur"] = (d["Statut"] == "Fumeur").astype(int)
    noms = {"age": "Âge", "bmi": "IMC", "children": "Enfants", "charges": "Charges", "fumeur": "Fumeur (oui = 1)"}
    matrice = corr_df.rename(columns=noms).corr().stack().reset_index()
    matrice.columns = ["v1", "v2", "corr"]
    matrice["etiquette"] = matrice["corr"].map(fr)
    ordre = list(noms.values())

    base = alt.Chart(matrice).encode(x=alt.X("v1:N", sort=ordre, title=None, axis=alt.Axis(labelAngle=-30)),
                                     y=alt.Y("v2:N", sort=ordre, title=None))
    carres = base.mark_rect().encode(color=alt.Color("corr:Q", scale=alt.Scale(scheme="redblue", reverse=True,
                                                                                domain=[-1, 1]),
                                                     title="Corrélation"))
    texte = base.mark_text(fontSize=15, fontWeight="bold").encode(
        text="etiquette:N", color=alt.condition("abs(datum.corr) > 0.6", alt.value("white"), alt.value("black")))
    st.altair_chart((carres + texte).properties(height=480), width="stretch")
    st.caption("**Comment lire** : chaque case donne la corrélation de Pearson entre deux variables (de -1 à +1). "
               "Rouge : elles montent ensemble ; bleu : sens inverse ; proche de 0 : pas de lien linéaire. "
               "Une corrélation faible n'exclut pas un effet caché : teste le filtre « Fumeur » seul pour voir l'IMC ressortir.")

# ---------------------------------------------------------------- Données
with onglets[3]:
    st.write(f"{len(d)} lignes affichées")
    st.dataframe(d[["age", "sex", "bmi", "children", "smoker", "region", "charges"]], width="stretch", height=450)
    st.download_button("Télécharger la sélection (CSV)", d[["age", "sex", "bmi", "children", "smoker", "region", "charges"]]
                       .to_csv(index=False).encode("utf-8"), file_name="selection_insurance.csv", mime="text/csv")
