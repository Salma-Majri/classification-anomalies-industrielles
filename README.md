# Classification d'anomalies industrielles

Application de Deep Learning dédiée à l'inspection visuelle d'écrous métalliques. À partir d'une image, elle prédit l'état de la pièce, fournit les probabilités des trois classes et propose une carte d'explicabilité Grad-CAM++.

**Projet intégrateur — Master Systèmes Distribués et Intelligence Artificielle (SDIA)**  
ENSET Mohammedia — Université Hassan II de Casablanca  
Module : Frameworks du Machine Learning & Deep Learning  
Année universitaire : 2026–2027  
Encadrement : Pr. Asmae Ouhmida

## 1. Fonctionnalités

- Classification supervisée en trois classes : normal, défaut superficiel et défaut critique.
- Comparaison d'un CNN de référence et d'un MobileNetV2 pré-entraîné sur ImageNet.
- API REST FastAPI avec documentation interactive Swagger.
- Interface Streamlit : accueil, prédiction, résultats, historique et informations sur le modèle.
- Affichage du score de confiance, des trois probabilités et du temps de traitement.
- Explicabilité optionnelle avec Grad-CAM++.
- Historique des prédictions avec SQLite, pagination et export CSV.
- Validation des fichiers et gestion des erreurs.

## 2. Architecture

```mermaid
flowchart LR
    U[Utilisateur] --> S[Interface Streamlit]
    S <-->|HTTP / JSON| A[API FastAPI]
    A --> P[Validation et prétraitement]
    P --> M[MobileNetV2]
    M --> R[Probabilités et classe prédite]
    M --> G[Grad-CAM++ optionnel]
    R --> A
    G --> A
    A <-->|Historique| B[(SQLite)]
```

Le modèle est chargé une seule fois au démarrage de l'API. L'interface communique uniquement avec les endpoints REST, sans charger TensorFlow ni accéder directement à la base de données.

## 3. Jeu de données

**Source :** [MVTec AD — catégorie metal_nut](https://www.mvtec.com/company/research/datasets/mvtec-ad).

| ID | Classe | Types MVTec AD | Nombre d'images |
|---:|---|---|---:|
| 0 | `normal` | `good` | 242 |
| 1 | `defaut_superficiel` | `scratch`, `color` | 45 |
| 2 | `defaut_critique` | `bent`, `flip` | 48 |
| | **Total** | | **335** |

Les catégories « superficiel » et « critique » constituent une convention de ce projet ; elles ne correspondent pas à des niveaux de gravité officiels de MVTec AD.

Découpage stratifié par type de défaut (graine 42) :

| Ensemble | Images |
|---|---:|
| Entraînement | 234 |
| Validation | 50 |
| Test | 51 |

Les données brutes ne sont pas incluses dans Git. Elles peuvent être obtenues auprès de MVTec, sous licence **CC BY-NC-SA 4.0**.

## 4. Approche Deep Learning

- **Prétraitement :** conversion RGB et redimensionnement à 224 × 224 × 3.
- **Normalisation :** intégrée dans chaque modèle ; l'API transmet des pixels compris entre 0 et 255, sans division supplémentaire par 255.
- **CNN de référence :** couches convolutives, pooling, Global Average Pooling, Dropout et sortie softmax.
- **MobileNetV2 :** transfert d'apprentissage, entraînement de la tête de classification puis fine-tuning des dernières couches.
- **Déséquilibre des classes :** pondération des classes et augmentation ciblée des données pour MobileNetV2.
- **Évaluation :** exactitude, F1 macro, rappel par classe et matrice de confusion.

### Résultats sur le jeu de test (51 images)

| Modèle | Exactitude | F1 macro |
|---|---:|---:|
| CNN de référence | 80,4 % | 51,6 % |
| **MobileNetV2** | **90,2 %** | **83,5 %** |

MobileNetV2 est le modèle retenu : il améliore le F1 macro de 31,9 points de pourcentage.

| Classe | Rappel de MobileNetV2 |
|---|---:|
| Normal | 100 % |
| Défaut superficiel | 66,7 % |
| Défaut critique | 62,5 % |

![Matrice de confusion du modèle final](results/confusion_matrix.png)

Trois des huit images critiques du jeu de test sont classées normales : malgré la bonne exactitude globale, cette limitation est importante pour le contrôle qualité.

### Explicabilité

![Exemples d'explicabilité Grad-CAM++](results/gradcam_exemples.png)

Grad-CAM++ met en évidence les zones ayant influencé la prédiction. La carte ne garantit pas la localisation exacte d'un défaut et ne constitue pas un masque de segmentation.

## 5. Structure du projet

```text
classification-anomalies-industrielles/
├── backend/
│   ├── app.py                  # API REST et cycle de vie
│   ├── settings.py             # Configuration
│   ├── preprocessing.py        # Validation et préparation des images
│   ├── model_service.py        # Chargement du modèle et inférence
│   ├── gradcam.py              # Algorithme Grad-CAM++
│   ├── explainability.py       # Intégration et encodage de la carte
│   ├── database.py             # Historique SQLite
│   ├── schemas.py              # Contrats Pydantic
│   ├── csv_export.py           # Export de l'historique
│   ├── requirements.txt
│   └── requirements-dev.txt
├── interface/                  # Interface Streamlit
├── models/
│   ├── best_model.keras
│   └── model_info.json
├── notebooks/
│   ├── entrainement_evaluation.ipynb
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── results/
│   ├── comparison.csv
│   ├── confusion_matrix.png
│   └── gradcam_exemples.png
├── tests/
│   ├── test_api.py
│   ├── test_database.py
│   ├── test_model_integration.py
│   ├── test_model_service.py
│   └── test_preprocessing.py
├── .gitignore
└── README.md
```

## 6. Installation et lancement

### Prérequis

- Git
- Python 3.12 (environnement de référence testé sous Ubuntu 22.04 / WSL2)
- TensorFlow 2.22.0 et Keras 3.15.1 (versions utilisées pour sauvegarder le modèle)

### Cloner le dépôt

```bash
git clone https://github.com/Salma-Majri/classification-anomalies-industrielles.git
cd classification-anomalies-industrielles
```

### Créer l'environnement virtuel

Sous Linux / WSL :

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Sous Windows (PowerShell, avec Python 3.12 installé) :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Installer les dépendances de l'API :

```bash
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
```

### Terminal 1 — démarrer l'API

Depuis la racine du dépôt, avec l'environnement virtuel activé :

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

- Documentation Swagger : <http://127.0.0.1:8000/docs>
- État du service : <http://127.0.0.1:8000/health>
- Informations du modèle : <http://127.0.0.1:8000/model-info>

Le modèle sauvegardé étant fourni dans `models/`, aucun réentraînement n'est nécessaire pour utiliser l'application.

### Terminal 2 — démarrer l'interface

Activer le même environnement dans un second terminal. Installer les dépendances de l'interface avec son fichier de dépendances, s'il est présent :

```bash
python -m pip install -r interface/requirements.txt
```

À défaut de fichier dédié, installer les dépendances de base de l'interface et compléter selon ses imports :

```bash
python -m pip install streamlit requests pandas pillow matplotlib plotly
```

Configurer l'adresse de l'API si nécessaire :

```bash
export ANOMALY_API_URL=http://127.0.0.1:8000
```

Sous PowerShell, l'équivalent est :

```powershell
$env:ANOMALY_API_URL = "http://127.0.0.1:8000"
```

Lancer l'interface avec le point d'entrée Streamlit prévu dans le projet :

```bash
python -m streamlit run interface/main.py
```

Ouvrir <http://localhost:8501>. Si le point d'entrée a été renommé, adapter le chemin à celui de l'interface présente dans le dépôt.

En cas d'erreur de chargement des DLL TensorFlow sous Windows, privilégier l'environnement WSL2 testé avec Python 3.12 et les versions indiquées dans les dépendances.

## 7. API REST

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/health` | État du modèle et de la base SQLite |
| GET | `/model-info` | Architecture, classes, métriques et limites |
| POST | `/predict` | Prédiction à partir d'une image |
| GET | `/history` | Historique paginé (`limit`, `offset`) |
| GET | `/history/export` | Export CSV des prédictions |

### Effectuer une prédiction

Exemple avec une image PNG locale (adapter le chemin du fichier) :

```bash
curl -X POST "http://127.0.0.1:8000/predict?include_gradcam=false" \
  -F "file=@image.png"
```

Avec Grad-CAM++, utiliser `include_gradcam=true` (valeur par défaut).

La réponse JSON contient notamment :

| Champ | Description |
|---|---|
| `predicted_class` | Classe prédite |
| `confidence` | Probabilité maximale (entre 0 et 1) |
| `probabilities` | Probabilités des trois classes |
| `processing_time_ms` | Temps de traitement en millisecondes |
| `gradcam` | Image PNG encodée en base64 ou valeur nulle |
| `gradcam_status` | `available`, `disabled` ou `unavailable` |
| `id`, `filename`, `timestamp` | Métadonnées de la prédiction |

Formats acceptés : **PNG, JPEG et WEBP**, dans la limite de 10 Mio et de 16 millions de pixels.

Principaux codes d'erreur : `413` (taille excessive), `415` (format non pris en charge), `422` (entrée invalide), `500` (échec interne), `503` (service indisponible).

### Historique

```bash
curl "http://127.0.0.1:8000/history?limit=20&offset=0"
curl -o predictions.csv "http://127.0.0.1:8000/history/export"
```

SQLite stocke les métadonnées des prédictions, sans conserver les images originales. La base locale est créée automatiquement dans `backend/storage/` et exclue de Git. Le chemin peut être configuré avec `ANOMALY_DB_PATH`.

## 8. Tests automatisés

```bash
python -m pip install -r backend/requirements-dev.txt
python -m pytest -q
```

**Dernière validation documentée : 34 tests réussis sur 34.**

La suite couvre le prétraitement, la validation des fichiers, l'inférence, la persistance SQLite, les endpoints, les erreurs et l'export CSV. Un test d'intégration charge le véritable modèle Keras et vérifie Grad-CAM++.

Les tests techniques de l'API sont distincts de l'évaluation statistique du modèle sur les 51 images du jeu de test.

## 9. Reproduire l'entraînement

Le notebook [entrainement_evaluation.ipynb](notebooks/entrainement_evaluation.ipynb) documente la préparation des données, l'entraînement, la comparaison et l'évaluation des modèles.

Pour le réexécuter, télécharger la catégorie `metal_nut` auprès de MVTec et adapter les chemins du notebook, initialement configurés pour Google Colab et Google Drive. Les fichiers CSV de découpage sont fournis dans `notebooks/`.

## 10. Limites et perspectives

- Collecter davantage d'exemples rares et diversifier les types de pièces.
- Améliorer le rappel des défauts critiques et régler les seuils sur la validation.
- Détecter les images hors distribution : le modèle attribue actuellement une classe même à une image sans écrou.
- Améliorer les performances d'inférence et l'explicabilité.
- Ajouter une authentification et préparer un déploiement sécurisé.

## 11. Équipe

- Salma Majri
- Fatima-Zahra Massane
- Houda El Jirari
