import pandas as pd
import streamlit as st

import api_client
from utils import label, percent

SIZE = 10


def render():
    st.title("Historique")
    st.button("Actualiser")  # un clic réexécute la page
    page = st.session_state.get("history_page", 0)
    try:
        data = api_client.history(SIZE, page * SIZE)
    except api_client.ApiError as error:
        st.error(str(error))
        return

    total = data["total"]
    if total == 0:
        st.info("L'historique est vide. Analysez une image pour le remplir.")
        return
    pages = (total - 1) // SIZE + 1
    if page >= pages:
        st.session_state["history_page"] = 0
        st.rerun()

    st.metric("Prédictions enregistrées", total)
    table = pd.DataFrame([{
        "N°": item["id"],
        "Date (UTC)": item["timestamp"][:19].replace("T", " "),
        "Fichier": item["filename"],
        "Classe": label(item["predicted_class"]),
        "Confiance": percent(item["confidence"]),
        "Durée (ms)": round(item["processing_time_ms"]),
        "Grad-CAM": {"available": "Disponible", "disabled": "Désactivée",
                     "unavailable": "Indisponible"}.get(item["gradcam_status"], item["gradcam_status"]),
    } for item in data["items"]])
    st.dataframe(table, hide_index=True, width="stretch")

    previous, position, following = st.columns([1, 2, 1])
    if previous.button("Page précédente", disabled=page == 0):
        st.session_state["history_page"] = page - 1
        st.rerun()
    position.write(f"Page {page + 1} sur {pages}")
    if following.button("Page suivante", disabled=page + 1 >= pages):
        st.session_state["history_page"] = page + 1
        st.rerun()

    try:
        st.download_button("Télécharger le CSV complet", api_client.export_csv(),
                           file_name="predictions.csv", mime="text/csv")
    except api_client.ApiError as error:
        st.error(f"Export indisponible. {error}")
