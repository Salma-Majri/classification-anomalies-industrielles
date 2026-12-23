"""Validation and inference preprocessing for the saved MobileNetV2."""

from io import BytesIO
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

from .settings import Settings, SUPPORTED_FORMATS


class ImageValidationError(ValueError):
    """Invalid uploaded image with a safe HTTP status and error message."""

    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


def decode_image(data: bytes, settings: Settings) -> Image.Image:
    """Decode a supported image, enforce resource limits and convert to RGB."""
    if not data:
        raise ImageValidationError("Le fichier est vide.")
    if len(data) > settings.max_upload_bytes:
        raise ImageValidationError("Le fichier dépasse la taille autorisée.", 413)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format not in SUPPORTED_FORMATS:
                    raise ImageValidationError("Format non accepté : PNG, JPEG ou WEBP attendu.", 415)
                if image.width * image.height > settings.max_image_pixels:
                    raise ImageValidationError("L'image contient trop de pixels.", 413)
                if getattr(image, "n_frames", 1) != 1:
                    raise ImageValidationError("Les images animées ne sont pas acceptées.", 415)
                image.load()
                # Respect camera orientation for JPEG uploads.
                return ImageOps.exif_transpose(image).convert("RGB")
    except ImageValidationError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageValidationError("L'image contient trop de pixels.", 413) from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImageValidationError("Le fichier n'est pas une image valide ou est corrompu.") from exc


def preprocess_image(image: Image.Image):
    """Use the training resize operation and keep raw RGB values in [0, 255]."""
    import numpy as np
    import tensorflow as tf

    from .settings import IMAGE_SIZE

    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    resized = tf.image.resize(pixels, IMAGE_SIZE, method="bilinear")
    # The saved model already rescales x to x / 127.5 - 1.
    # Never divide by 255 here.
    return tf.expand_dims(tf.cast(resized, tf.float32), axis=0)
