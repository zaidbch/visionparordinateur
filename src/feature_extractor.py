"""
Module d'Extraction de Caractéristiques Avancé (Feature Extraction Module)
Phase 2 : Extraction d'une signature visuelle globale combinant :
- Un histogramme de couleur HSV multi-zones (Global + Bloc Central + Quadrants Spatiaux)
  garantissant la prise en compte de la disposition spatiale (ciel en haut, sol en bas, objet au centre).
- Des descripteurs de texture et de forme globaux :
    * Histogramme LBP (Local Binary Patterns) pour les micro-textures
    * Histogramme d'orientation des contours (Gradients Sobel 8 directions) pour la structure géométrique
    * GLCM (Matrice de Co-occurrence des Niveaux de Gris) / Paramètres de Haralick
"""

import cv2
import numpy as np
from typing import Dict, Any, Tuple, Optional
from src.config import H_BINS, S_BINS, V_BINS, GLCM_LEVELS, LBP_BINS


class FeatureExtractor:
    """
    Extrait les descripteurs spatiaux de couleur HSV, de texture LBP,
    de contours directionnels et de texture GLCM Haralick.
    """

    def __init__(
        self,
        h_bins: int = 12,
        s_bins: int = 4,
        v_bins: int = 4,
        glcm_levels: int = GLCM_LEVELS,
        lbp_bins: int = 64
    ):
        self.h_bins = h_bins
        self.s_bins = s_bins
        self.v_bins = v_bins
        self.glcm_levels = glcm_levels
        self.lbp_bins = lbp_bins

    def _calc_hsv_hist(self, hsv_block: np.ndarray, h_bins: int, s_bins: int, v_bins: int) -> np.ndarray:
        """Calcule un histogramme 3D HSV normalisé sur un bloc d'image."""
        hist = cv2.calcHist(
            [hsv_block],
            [0, 1, 2],
            None,
            [h_bins, s_bins, v_bins],
            [0, 180, 0, 256, 0, 256]
        )
        hist = hist.flatten().astype(np.float32)
        total = hist.sum()
        if total > 0:
            hist /= total
        return hist

    def extract_spatial_color_histogram(self, img_hsv: np.ndarray) -> np.ndarray:
        """
        Extrait un histogramme spatial multi-zones dans l'espace HSV :
        1. Histogramme global (vue d'ensemble de l'image)
        2. Bloc central (zone critique où se situe l'objet d'intérêt)
        3. 4 quadrants (haut-gauche, haut-droit, bas-gauche, bas-droit)
        
        Cette disposition spatiale empêche qu'une image de ciel+désert (pyramide)
        ne matche une image d'animal sur sol brun, car les zones spatiales sont différenciées.
        """
        h, w, _ = img_hsv.shape

        # 1. Global (12 x 4 x 4 = 192 dimensions)
        global_hist = self._calc_hsv_hist(img_hsv, self.h_bins, self.s_bins, self.v_bins)

        # 2. Bloc central (couvre 50% central : de 25% à 75% en H et W)
        cy1, cy2 = int(h * 0.25), int(h * 0.75)
        cx1, cx2 = int(w * 0.25), int(w * 0.75)
        center_block = img_hsv[cy1:cy2, cx1:cx2]
        center_hist = self._calc_hsv_hist(center_block, self.h_bins, self.s_bins, self.v_bins)

        # 3. 4 quadrants spatiaux (8 x 4 x 4 = 128 par quadrant)
        half_h, half_w = h // 2, w // 2
        q_tl = self._calc_hsv_hist(img_hsv[:half_h, :half_w], 8, 4, 4)
        q_tr = self._calc_hsv_hist(img_hsv[:half_h, half_w:], 8, 4, 4)
        q_bl = self._calc_hsv_hist(img_hsv[half_h:, :half_w], 8, 4, 4)
        q_br = self._calc_hsv_hist(img_hsv[half_h:, half_w:], 8, 4, 4)
        quadrants_hist = np.concatenate([q_tl, q_tr, q_bl, q_br])
        q_total = quadrants_hist.sum()
        if q_total > 0:
            quadrants_hist /= q_total

        # Concaténation pondérée
        # Poids : 40% global, 35% centre (objet), 25% quadrants périphériques
        color_signature = np.concatenate([
            global_hist * 0.40,
            center_hist * 0.35,
            quadrants_hist * 0.25
        ])
        total = color_signature.sum()
        if total > 0:
            color_signature /= total

        return color_signature.astype(np.float32)

    def compute_lbp(self, gray: np.ndarray) -> np.ndarray:
        """
        Calcule la texture LBP (Local Binary Patterns) à 8 voisins
        quantifiée sur self.lbp_bins (64 bins).
        """
        h, w = gray.shape
        if h < 3 or w < 3:
            return np.zeros(self.lbp_bins, dtype=np.float32)

        center = gray[1:-1, 1:-1]
        lbp_code = np.zeros((h - 2, w - 2), dtype=np.uint8)

        offsets = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, 1),   (1, 1),  (1, 0),
            (1, -1),  (0, -1)
        ]

        for bit, (dy, dx) in enumerate(offsets):
            neighbor = gray[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
            lbp_code += ((neighbor >= center).astype(np.uint8) << bit)

        hist, _ = np.histogram(lbp_code.ravel(), bins=self.lbp_bins, range=(0, 256), density=False)
        hist = hist.astype(np.float32)
        total = hist.sum()
        if total > 0:
            hist /= total
        return hist

    def compute_edge_orientations(self, gray: np.ndarray, num_bins: int = 8) -> np.ndarray:
        """
        Histogramme d'orientation des contours (Sobel gradients) :
        Mesure la distribution des angles de contours (vertical, horizontal, diagonal).
        Permet de discriminer les formes organiques (animaux, éléphants)
        des structures rigides ou artificielles (bâtiments, pyramides, menorahs).
        """
        sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude, angle = cv2.cartToPolar(sobelx, sobely, angleInDegrees=True)

        # Filtrer le bruit basse énergie
        threshold = 20.0
        mask = magnitude > threshold
        if np.any(mask):
            hist, _ = np.histogram(
                angle[mask],
                bins=num_bins,
                range=(0, 360),
                weights=magnitude[mask]
            )
        else:
            hist = np.zeros(num_bins, dtype=np.float32)

        hist = hist.astype(np.float32)
        total = hist.sum()
        if total > 0:
            hist /= total
        return hist

    def compute_glcm_features(self, gray: np.ndarray) -> np.ndarray:
        """
        Calcule la Matrice de Co-occurrence des Niveaux de Gris (GLCM)
        et extrait les 5 moments de Haralick.
        """
        levels = self.glcm_levels
        quantized = (gray // (256 // levels)).astype(np.uint8)
        quantized = np.clip(quantized, 0, levels - 1)
        h, w = quantized.shape

        glcm = np.zeros((levels, levels), dtype=np.float64)
        directions = [(0, 1), (1, 0), (1, 1), (-1, 1)]

        for dy, dx in directions:
            if dy >= 0:
                y1, y2 = 0, h - dy
                ny1, ny2 = dy, h
            else:
                y1, y2 = -dy, h
                ny1, ny2 = 0, h + dy

            if dx >= 0:
                x1, x2 = 0, w - dx
                nx1, nx2 = dx, w
            else:
                x1, x2 = -dx, w
                nx1, nx2 = 0, w + dx

            p1 = quantized[y1:y2, x1:x2].ravel()
            p2 = quantized[ny1:ny2, nx1:nx2].ravel()

            np.add.at(glcm, (p1, p2), 1)
            np.add.at(glcm, (p2, p1), 1)

        total_glcm = glcm.sum()
        if total_glcm > 0:
            glcm /= total_glcm

        i_idx, j_idx = np.indices((levels, levels))
        diff = i_idx - j_idx

        contrast = np.sum(glcm * (diff ** 2))
        dissimilarity = np.sum(glcm * np.abs(diff))
        homogeneity = np.sum(glcm / (1.0 + diff ** 2))
        energy = np.sum(glcm ** 2)

        mean_i = np.sum(i_idx * glcm)
        mean_j = np.sum(j_idx * glcm)
        var_i = np.sum(((i_idx - mean_i) ** 2) * glcm)
        var_j = np.sum(((j_idx - mean_j) ** 2) * glcm)
        std_prod = np.sqrt(var_i * var_j)
        correlation = np.sum((i_idx - mean_i) * (j_idx - mean_j) * glcm) / (std_prod + 1e-10)

        max_diff_sq = (levels - 1) ** 2
        norm_contrast = contrast / (max_diff_sq + 1e-10)
        norm_dissim = dissimilarity / (levels - 1 + 1e-10)
        norm_corr = (correlation + 1.0) / 2.0

        return np.array([norm_contrast, norm_dissim, homogeneity, energy, norm_corr], dtype=np.float32)

    def extract_texture_signature(self, gray: np.ndarray) -> np.ndarray:
        """
        Combine les descripteurs de texture LBP, l'orientation des contours Sobel
        et les descripteurs statistiques GLCM.
        """
        lbp_hist = self.compute_lbp(gray)                   # 64 dims
        edge_orient = self.compute_edge_orientations(gray)   # 8 dims
        haralick = self.compute_glcm_features(gray)         # 5 dims

        # Pondération interne des composantes de structure
        texture_vec = np.concatenate([
            lbp_hist * 0.50,
            edge_orient * 0.35,
            haralick * 0.15
        ])
        total = texture_vec.sum()
        if total > 0:
            texture_vec /= total
        return texture_vec.astype(np.float32)

    def extract_signature(self, preprocessed: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """
        Extrait la signature visuelle globale complète :
        - 'color': vecteur spatial HSV (global + centre + quadrants)
        - 'texture': texture LBP + contours directionnels + Haralick
        - 'combined': concaténation normalisée
        """
        hsv = preprocessed["hsv"]
        gray = preprocessed["gray"]

        color_feat = self.extract_spatial_color_histogram(hsv)
        texture_feat = self.extract_texture_signature(gray)

        combined = np.concatenate([color_feat * 0.60, texture_feat * 0.40])
        comb_sum = combined.sum()
        if comb_sum > 0:
            combined /= comb_sum

        return {
            "color": color_feat,
            "texture": texture_feat,
            "combined": combined.astype(np.float32)
        }
