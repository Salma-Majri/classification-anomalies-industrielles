import plotly.graph_objects as go
import streamlit as st

from config import CLASSES
from utils import decode_gradcam, label, percent


def render():
    st.title("Résultats")
    analysis = st.session_state.get("analysis")
    if not analysis:
        st.info("Aucune image analysée pour le moment.")
        if st.button("Choisir une image"):
            st.switch_page(st.session_state["pages"]["prediction"])
        return

    result = analysis["result"]
    info = CLASSES[result["predicted_class"]]
    st.markdown(f"<h2 style='color:{info['color']}'>{info['label']}</h2>", unsafe_allow_html=True)
    st.write(f"Le modèle classe cette image comme « {info['label'].lower()} » avec une confiance de "
             f"{percent(result['confidence'])}. {info['advice']}")
    st.warning(result.get("message", "Interprétez ce résultat en tenant compte des limites du modèle."))

    confidence, duration, number = st.columns(3)
    confidence.metric("Confiance", percent(result["confidence"]))
    duration.metric("Temps de traitement", f"{result['processing_time_ms']:.0f} ms")
    number.metric("Prédiction n°", result["id"])

    original, heatmap = st.columns(2)
    original.image(analysis["image"], caption="Image analysée", width="stretch")
    with heatmap:
        if result["gradcam_status"] == "available" and result.get("gradcam"):
            overlay = decode_gradcam(result["gradcam"])
            if overlay is None:
                st.error("La carte Grad-CAM++ reçue est illisible. La prédiction reste affichée.")
            else:
                st.image(overlay, caption="Grad-CAM++", width="stretch")
                st.caption("Zones ayant influencé la décision du modèle. Cette visualisation ne "
                           "constitue pas une localisation certaine du défaut.")
        elif result["gradcam_status"] == "disabled":
            st.info("Carte Grad-CAM++ désactivée pour cette analyse.")
        else:
            st.info("Carte Grad-CAM++ indisponible pour cette analyse.")

    st.subheader("Probabilités des trois classes")
    ranked = sorted(result["probabilities"].items(), key=lambda item: item[1])
    figure = go.Figure(go.Bar(
        x=[value * 100 for _, value in ranked], y=[label(name) for name, _ in ranked],
        orientation="h", marker_color=[CLASSES[name]["color"] for name, _ in ranked],
        text=[percent(value) for _, value in ranked], textposition="auto",
    ))
    figure.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0),
                         xaxis=dict(range=[0, 100], title="Probabilité (%)"))
    st.plotly_chart(figure)
