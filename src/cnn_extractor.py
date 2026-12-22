"""
Extracteur de Caractéristiques CNN Profond (Deep CNN Feature Extractor)
Utilise EfficientNetB0 pré-entraîné sur ImageNet pour extraire des embeddings
sémantiques de 1280 dimensions, bien plus discriminants que les descripteurs
manuels HSV/LBP/GLCM pour la recherche par similarité visuelle.
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Silence TF logs

import numpy as np
import cv2
from typing import Union, Optional
from pathlib import Path


# Global model cache (loaded once)
_model = None
_preprocess_fn = None


def _get_model():
    """Charge le modèle EfficientNetB0 une seule fois (lazy loading)."""
    global _model, _preprocess_fn
    if _model is None:
        from tensorflow.keras.applications import EfficientNetB0
        from tensorflow.keras.applications.efficientnet import preprocess_input
        _model = EfficientNetB0(
            include_top=False,
            pooling='avg',
            weights='imagenet',
            input_shape=(224, 224, 3)
        )
        _model.trainable = False
        _preprocess_fn = preprocess_input
    return _model, _preprocess_fn


def extract_cnn_feature(image_source: Union[str, Path, bytes, np.ndarray]) -> Optional[np.ndarray]:
    """
    Extrait un vecteur d'embedding CNN de 1280 dimensions depuis une image.
    
    Args:
        image_source: chemin, bytes, ou tableau numpy BGR
    
    Returns:
        Vecteur numpy float32 de forme (1280,), normalisé L2, ou None si erreur.
    """
    import tensorflow as tf

    # Chargement de l'image
    if isinstance(image_source, (str, Path)):
        path_str = str(image_source)
        if not os.path.exists(path_str):
            return None
        try:
            data = np.fromfile(path_str, dtype=np.uint8)
            img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            img_bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
    elif isinstance(image_source, (bytes, bytearray)):
        nparr = np.frombuffer(image_source, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    elif isinstance(image_source, np.ndarray):
        img_bgr = image_source.copy()
    else:
        return None

    if img_bgr is None:
        return None

    # Assurer 3 canaux BGR
    if len(img_bgr.shape) == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)

    # BGR → RGB puis resize 224x224 (taille d'entrée EfficientNetB0)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)

    model, preprocess_fn = _get_model()

    # Prétraitement EfficientNet et inférence
    img_array = img_resized.astype(np.float32)
    img_array = preprocess_fn(img_array)
    img_batch = np.expand_dims(img_array, axis=0)

    embedding = model.predict(img_batch, verbose=0)[0]  # (1280,)

    # Normalisation L2 (cosine similarity ready)
    norm = np.linalg.norm(embedding)
    if norm > 1e-10:
        embedding = embedding / norm

    return embedding.astype(np.float32)


def extract_cnn_batch(image_paths: list, batch_size: int = 32) -> np.ndarray:
    """
    Extrait les embeddings CNN pour une liste de chemins d'images par batches.
    
    Args:
        image_paths: liste de chemins (str ou Path)
        batch_size: taille du batch pour l'inférence GPU/CPU
    
    Returns:
        Matrice float32 de shape (N, 1280) avec embeddings normalisés.
    """
    import tensorflow as tf
    from tensorflow.keras.applications.efficientnet import preprocess_input

    model, preprocess_fn = _get_model()

    total = len(image_paths)
    all_embeddings = np.zeros((total, 1280), dtype=np.float32)

    for batch_start in range(0, total, batch_size):
        batch_paths = image_paths[batch_start: batch_start + batch_size]
        batch_imgs = []
        valid_indices = []

        for local_i, path in enumerate(batch_paths):
            path_str = str(path)
            try:
                data = np.fromfile(path_str, dtype=np.uint8)
                img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            except Exception:
                img_bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)

            if img_bgr is None:
                # Image invalide → vecteur zéro
                continue

            if len(img_bgr.shape) == 2:
                img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
            elif img_bgr.shape[2] == 4:
                img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
            batch_imgs.append(img_resized.astype(np.float32))
            valid_indices.append(batch_start + local_i)

        if batch_imgs:
            batch_array = np.stack(batch_imgs, axis=0)
            batch_array = preprocess_fn(batch_array)
            embeddings = model.predict(batch_array, verbose=0)

            # Normalisation L2 par ligne
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-10)
            embeddings = embeddings / norms

            for local_j, global_i in enumerate(valid_indices):
                all_embeddings[global_i] = embeddings[local_j]

    return all_embeddings
