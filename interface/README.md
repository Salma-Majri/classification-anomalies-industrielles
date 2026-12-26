# Interface Streamlit

Depuis la racine du projet, le backend étant démarré :

    python -m pip install -r interface/requirements.txt
    python -m streamlit run interface/main.py

Adresse : http://localhost:8501
URL de l'API (facultatif) : variable `ANOMALY_API_URL`.

Tests :

    python -m pip install -r interface/requirements-dev.txt
    python -m pytest interface/tests
