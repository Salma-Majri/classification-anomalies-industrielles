# Classification d'anomalies industrielles

Projet intégrateur Deep Learning (projet 3), encadré par Pr. Asmae Ouhmida.

Application qui analyse l'image d'un écrou métallique et indique son état, avec un niveau de confiance :

- état normal ;
- défaut superficiel ;
- défaut critique.

> Projet en cours de développement. La prédiction est produite par une intelligence artificielle et doit être interprétée avec prudence.

## Équipe

| Membre | Partie | Responsabilités |
|---|---|---|
| Salma Majri | A : données et modèle | préparation, entraînement, évaluation, Grad-CAM |
| Massane Fatima Zahre | B : API FastAPI | `app.py`, `preprocessing.py`, tests |
| Houda El Jirari | C : interface Streamlit | 4 écrans, 3 fonctions complémentaires |

Le rapport, la présentation et la vidéo sont réalisés à trois.

## Architecture

Utilisateur → Interface (Streamlit) → API (FastAPI) → Prétraitement → Modèle → Prédiction → Résultat

## Données

[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), catégorie `metal_nut`, licence CC BY-NC-SA 4.0 (usage non commercial). Les images ne sont pas incluses dans ce dépôt.

| Classe | Dossiers MVTec |
|---|---|
| normal | `good` |
| defaut_superficiel | `scratch`, `color` |
| defaut_critique | `bent`, `flip` |

La répartition « superficiel / critique » est un choix de l'équipe, MVTec ne fournit pas de niveau de gravité.

Découpage : 70 % entraînement, 15 % validation, 15 % test, stratifié par type de défaut.

Référence : P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, *MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.

## Modèles prévus

- Référence : petit CNN.
- Amélioré : MobileNetV2 pré-entraîné sur ImageNet.


## Installation et lancement

Ces commandes seront valables une fois l'API et l'interface développées.

```bash
pip install -r backend/requirements.txt
uvicorn backend.app:app --reload
streamlit run interface/main.py
```

Documentation de l'API : http://127.0.0.1:8000/docs
