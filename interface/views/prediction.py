import streamlit as st

import api_client
from utils import check_image


def render():
    st.title("Prédiction")
    st.write("Importez la photo d'un seul écrou (PNG, JPEG ou WEBP, 10 Mio maximum).")
    uploaded = st.file_uploader("Image de l'écrou", type=["png", "jpg", "jpeg", "webp"])
    include_gradcam = st.toggle("Afficher les zones qui ont influencé la décision (Grad-CAM++)", value=True)

    content, problem = None, None
    if uploaded is not None:
        content = uploaded.getvalue()
        problem = check_image(content)
        if problem:
            st.error(problem)
        else:
            st.image(content, caption=uploaded.name, width=320)

    # La requête part uniquement au clic : pas de doublon à chaque réexécution.
    if st.button("Analyser l'image", type="primary"):
        if uploaded is None:
            st.warning("Sélectionnez d'abord une image.")
        elif not problem:
            try:
                with st.spinner("Analyse en cours..."):
                    result = api_client.predict(uploaded.name, content, uploaded.type, include_gradcam)
            except api_client.ApiError as error:
                st.error(str(error))
            else:
                st.session_state["analysis"] = {"result": result, "image": content}
                st.switch_page(st.session_state["pages"]["results"])
