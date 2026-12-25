"""Fonctions sans dépendance à Streamlit, faciles à tester."""
import base64
import warnings
from io import BytesIO

from PIL import Image

from config import CLASSES, MAX_BYTES, MAX_PIXELS


def check_image(content: bytes) -> str | None:
    """Contrôle avant envoi. Renvoie un message d'erreur, ou None si l'image est acceptable."""
    if not content:
        return "Le fichier est vide."
    if len(content) > MAX_BYTES:
        return "Le fichier dépasse 10 Mio."
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(BytesIO(content)) as image:
                if image.format not in {"PNG", "JPEG", "WEBP"}:
                    return "Format non accepté : PNG, JPEG ou WEBP attendu."
                if image.width * image.height > MAX_PIXELS:
                    return "L'image dépasse 16 millions de pixels."
                if getattr(image, "n_frames", 1) != 1:
                    return "Les images animées ne sont pas acceptées."
                image.load()
    except Exception:
        return "Le fichier n'est pas une image valide ou est corrompu."
    return None


def decode_gradcam(encoded: str) -> Image.Image | None:
    try:
        image = Image.open(BytesIO(base64.b64decode(encoded, validate=True)))
        image.load()
        return image
    except Exception:
        return None


def label(class_id: str) -> str:
    return CLASSES.get(class_id, {}).get("label", class_id)


def percent(value: float) -> str:
    return f"{value * 100:.2f} %".replace(".", ",")
