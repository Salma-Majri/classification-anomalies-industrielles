"""Point d'entrée : python -m streamlit run interface/main.py"""
import streamlit as st

import api_client
from views import history, home, model_info, prediction, results

st.set_page_config(page_title="NutInspect", page_icon="🔩", layout="wide")

PAGES = {
    "home": st.Page(home.render, title="Accueil", url_path="accueil", default=True),
    "prediction": st.Page(prediction.render, title="Prédiction", url_path="prediction"),
    "results": st.Page(results.render, title="Résultats", url_path="resultats"),
    "history": st.Page(history.render, title="Historique", url_path="historique"),
    "model": st.Page(model_info.render, title="Informations sur le modèle", url_path="modele"),
}
st.session_state["pages"] = PAGES
current = st.navigation(list(PAGES.values()))

with st.sidebar:
    try:
        api_client.health()
        st.success("API disponible")
    except api_client.ApiError as error:
        st.error(f"API indisponible. {error}")
    st.caption("Prototype pédagogique. Les prédictions sont produites par une intelligence artificielle.")

current.run()
