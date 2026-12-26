import streamlit as st

from config import ASSETS, CLASSES


def render():
    text, picture = st.columns([3, 2], vertical_alignment="center")
    with text:
        st.title("NutInspect")
        st.subheader("Contrôle visuel des écrous métalliques")
        st.write(
            "En production, l'inspection à l'œil est lente et varie d'un contrôleur à l'autre. "
            "NutInspect analyse la photo d'un écrou et propose son état, avec un niveau de confiance, "
            "pour aider le contrôleur à décider."
        )
        if st.button("Analyser une image", type="primary"):
            st.switch_page(st.session_state["pages"]["prediction"])
    with picture:
        st.image(str(ASSETS / "ecrou.svg"), caption="Illustration d'un écrou rayé")

    st.header("Les trois états reconnus")
    for column, info in zip(st.columns(3), CLASSES.values()):
        with column:
            st.markdown(f"<h4 style='color:{info['color']}'>{info['label']}</h4>", unsafe_allow_html=True)
            st.write(info["advice"])
