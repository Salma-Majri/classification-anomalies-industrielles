import pandas as pd
import streamlit as st

import api_client
from config import CONFUSION_MATRIX
from utils import label, percent


def render():
    st.title("Informations sur le modèle")
    try:
        info = api_client.model_info()
    except api_client.ApiError as error:
        st.error(str(error))
        return

    size = " × ".join(map(str, info["taille_entree"]))
    st.markdown(
        f"- **Framework :** {info['framework']}\n"
        f"- **Architecture :** {info['architecture']}\n"
        f"- **Entrée :** {size}\n"
        f"- **Prétraitement :** {info['format']}\n"
        f"- **Classes :** {', '.join(label(c) for c in info['classes'])}\n"
        "- **Données :** MVTec AD, catégorie metal_nut (licence CC BY-NC-SA 4.0)"
    )
    st.header("Performances sur le jeu de test")
    st.caption("Mesurées sur l'ensemble de test. Elles diffèrent de la confiance d'une prédiction.")
    metrics = info["metriques_test"]
    accuracy, f1 = st.columns(2)
    accuracy.metric("Exactitude (accuracy)", percent(metrics["exactitude"]))
    f1.metric("F1-score macro", percent(metrics["f1_macro"]))
    st.dataframe(pd.DataFrame(
        [{"Classe": label(c), "Rappel": percent(v)} for c, v in metrics["rappel_par_classe"].items()]
    ), hide_index=True)
    if CONFUSION_MATRIX.is_file():
        st.image(str(CONFUSION_MATRIX), caption="Matrice de confusion (jeu de test)", width=560)

    st.header("Limites")
    for limit in info["limites"]:
        st.markdown(f"- {limit}")
    st.info("Les prédictions sont produites par une intelligence artificielle.")
