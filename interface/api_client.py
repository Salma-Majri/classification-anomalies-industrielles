"""Seul module qui communique avec l'API FastAPI."""
import requests

from config import API_URL


class ApiError(Exception):
    """Erreur dont le message peut être affiché à l'utilisateur."""


def _detail(response) -> str:
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        return "Aucun détail fourni par le serveur."
    if isinstance(detail, list):  # erreurs de validation FastAPI
        return " ; ".join(str(e.get("msg", e)) if isinstance(e, dict) else str(e) for e in detail)
    return str(detail)


def _request(method: str, path: str, timeout=(5, 30), **kwargs):
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
    except requests.Timeout as exc:
        raise ApiError("L'API met trop de temps à répondre. Vérifiez l'historique avant de réessayer.") from exc
    except requests.RequestException as exc:
        raise ApiError(f"Impossible de joindre l'API ({API_URL}). Vérifiez que le backend est démarré.") from exc
    if response.status_code != 200:
        raise ApiError(f"Erreur {response.status_code} : {_detail(response)}")
    return response


def _json(response, required: tuple) -> dict:
    try:
        data = response.json()
    except ValueError as exc:
        raise ApiError("L'API a renvoyé une réponse illisible.") from exc
    if not isinstance(data, dict) or any(key not in data for key in required):
        raise ApiError("La réponse de l'API est incomplète.")
    return data


def health() -> dict:
    return _json(_request("GET", "/health", timeout=(2, 5)), ("status",))


def model_info() -> dict:
    keys = ("framework", "architecture", "classes", "taille_entree", "format", "metriques_test", "limites")
    return _json(_request("GET", "/model-info"), keys)


def predict(name: str, content: bytes, mime: str, include_gradcam: bool) -> dict:
    response = _request("POST", "/predict", timeout=(5, 120),
                        params={"include_gradcam": include_gradcam},
                        files={"file": (name, content, mime)})
    return _json(response, ("predicted_class", "confidence", "probabilities",
                            "processing_time_ms", "gradcam_status", "id"))


def history(limit: int, offset: int) -> dict:
    return _json(_request("GET", "/history", params={"limit": limit, "offset": offset}),
                 ("total", "items"))


def export_csv() -> bytes:
    return _request("GET", "/history/export").content
