"""
Module de Prétraitement (Preprocessing Module)
Phase 1 : Redimensionnement uniforme et conversion dans l'espace colorimétrique HSV.
"""

import os
from pathlib import Path
from typing import Union, Tuple, Optional, Dict, Any
import cv2
import numpy as np

from src.config import TARGET_SIZE


class ImagePreprocessor:
    """
    Responsable du chargement, redimensionnement uniforme et conversion
    des espaces colorimétriques (BGR -> HSV, BGR -> Grayscale).
    """

    def __init__(self, target_size: Tuple[int, int] = TARGET_SIZE):
        self.target_size = target_size

    def load_image(self, source: Union[str, Path, bytes, np.ndarray]) -> Optional[np.ndarray]:
        """
        Charge une image depuis un chemin, un tableau numpy ou un flux binaire.
        Garantit le retour d'une image BGR à 3 canaux uint8.
        """
        if isinstance(source, np.ndarray):
            img = source
        elif isinstance(source, (str, Path)):
            path_str = str(source)
            if not os.path.exists(path_str):
                return None
            # cv2.imread peut échouer sur des chemins avec caractères spéciaux sous Windows
            # Utilisation de np.fromfile pour une robustesse maximale
            try:
                data = np.fromfile(path_str, dtype=np.uint8)
                img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            except Exception:
                img = cv2.imread(path_str, cv2.IMREAD_COLOR)
        elif isinstance(source, (bytes, bytearray)):
            nparr = np.frombuffer(source, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        else:
            return None

        if img is None:
            return None

        # S'assurer d'avoir 3 canaux
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        return img

    def resize(self, img_bgr: np.ndarray, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Redimensionne uniformément l'image à la taille cible (width, height).
        cv2.INTER_AREA est optimal pour la réduction de taille.
        """
        size = target_size or self.target_size
        return cv2.resize(img_bgr, size, interpolation=cv2.INTER_AREA)

    def to_hsv(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Convertit l'image BGR vers l'espace colorimétrique HSV (Teinte, Saturation, Valeur).
        H : [0, 179]
        S : [0, 255]
        V : [0, 255]
        """
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    def to_gray(self, img_bgr: np.ndarray) -> np.ndarray:
        """Convertit l'image BGR en niveaux de gris (pour l'analyse de texture)."""
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    def preprocess(self, source: Union[str, Path, bytes, np.ndarray]) -> Optional[Dict[str, Any]]:
        """
        Exécute la chaîne complète de prétraitement :
        1. Chargement robuste
        2. Sauvegarde de la taille originale
        3. Redimensionnement uniforme
        4. Conversion en HSV et Grayscale
        """
        img_bgr_raw = self.load_image(source)
        if img_bgr_raw is None:
            return None

        orig_shape = img_bgr_raw.shape
        img_bgr = self.resize(img_bgr_raw)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_hsv = self.to_hsv(img_bgr)
        img_gray = self.to_gray(img_bgr)

        return {
            "bgr": img_bgr,
            "rgb": img_rgb,
            "hsv": img_hsv,
            "gray": img_gray,
            "orig_shape": orig_shape
        }
