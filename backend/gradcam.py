"""Grad-CAM / Grad-CAM++ pour best_model.keras (MobileNetV2)."""
import keras
import matplotlib
import numpy as np
import tensorflow as tf
from PIL import Image


def _preprocess_like_model(modele, x):
    base = next(c for c in modele.layers if isinstance(c, keras.Model))
    position = modele.layers.index(base)
    for couche in modele.layers[:position]:
        if not isinstance(couche, keras.layers.InputLayer):
            x = couche(x)
    return base, position, x


def gradcam(modele, image, classe=None, mode="gradcam_pp", alpha=0.45, seuil=0.15):
    """Renvoie (overlay_pil, classe_idx, proba) bach l-affichage w l-prédiction ykono mtabeqin."""
    image_rgb = image.convert("RGB")
    x = tf.cast(tf.image.resize(np.array(image_rgb), (224, 224))[None], tf.float32)

    base, position, x_prep = _preprocess_like_model(modele, x)

    with tf.GradientTape() as tape1:
        with tf.GradientTape() as tape2:
            with tf.GradientTape() as tape3:
                cartes = base(x_prep, training=False)
                tape3.watch(cartes)
                sortie = cartes
                for couche in modele.layers[position + 1:]:
                    sortie = couche(sortie, training=False)
                probs = sortie
                if classe is None:
                    classe = int(tf.argmax(probs[0]))
                score = sortie[:, classe]
                y_exp = tf.exp(score)

            grad1 = tape3.gradient(y_exp, cartes)
        grad2 = tape2.gradient(grad1, cartes)
    grad3 = tape1.gradient(grad2, cartes)

    if mode == "gradcam_pp":
        denom = 2.0 * grad2 + tf.reduce_sum(cartes * grad3, axis=(1, 2), keepdims=True)
        denom = tf.where(denom != 0.0, denom, tf.ones_like(denom))
        alpha_map = grad2 / denom
        alpha_map = tf.where(grad1 > 0.0, alpha_map, tf.zeros_like(alpha_map))
        poids = tf.reduce_sum(alpha_map * tf.nn.relu(grad1), axis=(1, 2), keepdims=True)
    else:
        poids = tf.reduce_mean(grad1, axis=(1, 2), keepdims=True)

    carte = tf.nn.relu(tf.reduce_sum(poids * cartes, axis=-1))[0].numpy()
    carte = np.where(carte >= seuil * (carte.max() + 1e-8), carte, 0.0)
    carte = carte / (carte.max() + 1e-8)

    carte_img = Image.fromarray(np.uint8(carte * 255)).resize(image_rgb.size, Image.BILINEAR)
    cmap = matplotlib.colormaps["inferno"]
    couleurs = Image.fromarray(np.uint8(cmap(np.array(carte_img) / 255.0)[..., :3] * 255))
    overlay = Image.blend(image_rgb, couleurs, alpha)
    return overlay, classe, float(probs[0, classe].numpy())
