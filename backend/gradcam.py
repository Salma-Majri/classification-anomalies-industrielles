"""Grad-CAM pour best_model.keras (MobileNetV2)."""
import matplotlib
import numpy as np
import tensorflow as tf
import keras
from PIL import Image


def gradcam(modele, image, classe=None):
    """Reçoit une image PIL, renvoie l'image PIL avec la carte de chaleur.

    classe : indice de la classe à expliquer (par défaut la classe prédite).
    """
    image = image.convert("RGB")
    x = tf.image.resize(np.array(image), (224, 224))[None]

    base = next(c for c in modele.layers if isinstance(c, keras.Model))
    position = modele.layers.index(base)

    # Couches avant la base (normalisation), sans la couche d'entrée
    for couche in modele.layers[:position]:
        if not isinstance(couche, keras.layers.InputLayer):
            x = couche(x)

    with tf.GradientTape() as tape:
        cartes = base(x, training=False)
        tape.watch(cartes)
        sortie = cartes
        for couche in modele.layers[position + 1:]:
            sortie = couche(sortie, training=False)
        if classe is None:
            classe = int(tf.argmax(sortie[0]))
        score = sortie[:, classe]

    gradients = tape.gradient(score, cartes)
    poids = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    carte = tf.nn.relu(tf.reduce_sum(poids * cartes, axis=-1))[0].numpy()
    carte = carte / (carte.max() + 1e-8)

    carte = Image.fromarray(np.uint8(carte * 255)).resize(image.size, Image.BILINEAR)
    couleurs = matplotlib.colormaps["jet"](np.array(carte) / 255.0)[..., :3]
    couleurs = Image.fromarray(np.uint8(couleurs * 255))
    return Image.blend(image, couleurs, 0.4)
