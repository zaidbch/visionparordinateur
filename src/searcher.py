"""
Module de Recherche et Reconnaissance (Search / Inference Module)
Phase 4 : Calcul de la distance de Bhattacharyya, euclidienne ou hybride
pour renvoyer les N images les plus similaires a une requete.
"""

import time
from pathlib import Path
from typing import List, Dict, Any, Union, Optional
import numpy as np

from src.config import DATA_DIR, INDEX_FILE, METADATA_FILE, DEFAULT_COLOR_WEIGHT, DEFAULT_TEXTURE_WEIGHT
from src.preprocessor import ImagePreprocessor
from src.feature_extractor import FeatureExtractor
from src.indexer import DatasetIndexer


class SimilaritySearcher:
    """
    Moteur de recherche par similarite visuelle.
    Calcule les distances (Bhattacharyya, Euclidienne, Chi2, Cosinus) de maniere
    entierement vectorisee pour des reponses instantanees en millisecondes.
    """

    def __init__(
        self,
        index_file: Path = INDEX_FILE,
        metadata_file: Path = METADATA_FILE,
        data_dir: Path = DATA_DIR
    ):
        self.data_dir = Path(data_dir)
        self.preprocessor = ImagePreprocessor()
        self.extractor = FeatureExtractor()

        # Chargement de l'index
        self.matrices, self.metadata = DatasetIndexer.load_index(index_file, metadata_file)
        self.color_matrix = self.matrices["color"]        # Shape (N, D_color)
        self.texture_matrix = self.matrices["texture"]    # Shape (N, D_texture)
        self.combined_matrix = self.matrices["combined"]  # Shape (N, D_comb)
        self.total_images = len(self.metadata)

        # Pre-calcul des racines carrees pour accelerer Bhattacharyya
        self.sqrt_color = np.sqrt(np.maximum(self.color_matrix, 0.0))
        self.sqrt_texture = np.sqrt(np.maximum(self.texture_matrix, 0.0))
        self.sqrt_combined = np.sqrt(np.maximum(self.combined_matrix, 0.0))

    # ==========================================
    # Metriques de Distance Vectorisees
    # ==========================================

    @staticmethod
    def bhattacharyya_distance(sqrt_mat: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
        """
        Distance de Bhattacharyya vectorisee :
        BC(P, Q) = sum_i sqrt(P_i * Q_i)
        D_B(P, Q) = sqrt(1 - BC(P, Q))
        Valeur comprise entre 0.0 (identique) et 1.0 (disjoint).
        """
        sqrt_q = np.sqrt(np.maximum(query_vec, 0.0))
        bc = np.dot(sqrt_mat, sqrt_q)
        bc = np.clip(bc, 0.0, 1.0)
        return np.sqrt(1.0 - bc)

    @staticmethod
    def euclidean_distance(matrix: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
        """
        Distance Euclidienne vectorisee (L2) :
        D_E(P, Q) = sqrt(sum_i (P_i - Q_i)^2)
        """
        diff = matrix - query_vec
        return np.sqrt(np.sum(diff ** 2, axis=1))

    @staticmethod
    def chi_square_distance(matrix: np.ndarray, query_vec: np.ndarray, eps: float = 1e-10) -> np.ndarray:
        """
        Distance du Chi-deux (Chi-Square) standard pour histogrammes :
        D_Chi2(P, Q) = 0.5 * sum_i ((P_i - Q_i)^2 / (P_i + Q_i + eps))
        """
        diff_sq = (matrix - query_vec) ** 2
        denom = matrix + query_vec + eps
        return 0.5 * np.sum(diff_sq / denom, axis=1)

    @staticmethod
    def cosine_distance(matrix: np.ndarray, query_vec: np.ndarray, eps: float = 1e-10) -> np.ndarray:
        """
        Distance Cosinus :
        D_Cos(P, Q) = 1 - (P . Q) / (||P|| * ||Q||)
        """
        dot_prod = np.dot(matrix, query_vec)
        norm_mat = np.linalg.norm(matrix, axis=1)
        norm_q = np.linalg.norm(query_vec)
        sim = dot_prod / (norm_mat * norm_q + eps)
        sim = np.clip(sim, -1.0, 1.0)
        return 1.0 - sim

    def compute_distance(
        self,
        query_sig: Dict[str, np.ndarray],
        metric: str = "bhattacharyya",
        mode: str = "hybrid",
        color_weight: float = DEFAULT_COLOR_WEIGHT,
        texture_weight: float = DEFAULT_TEXTURE_WEIGHT
    ) -> np.ndarray:
        """
        Calcule les distances de la requete vers toutes les images de la base.
        mode :
        - 'hybrid' : combinaison ponderee (w_color * dist_color + w_texture * dist_texture)
        - 'color' : distance uniquement sur l'histogramme de couleur HSV
        - 'texture' : distance uniquement sur la texture (LBP + GLCM)
        - 'combined' : distance sur le vecteur complet concatene
        """
        metric = metric.lower()

        if mode == "color":
            if metric == "bhattacharyya":
                return self.bhattacharyya_distance(self.sqrt_color, query_sig["color"])
            elif metric == "euclidean":
                return self.euclidean_distance(self.color_matrix, query_sig["color"])
            elif metric == "chi_square":
                return self.chi_square_distance(self.color_matrix, query_sig["color"])
            elif metric == "cosine":
                return self.cosine_distance(self.color_matrix, query_sig["color"])
            else:
                raise ValueError(f"Metrique non supportee : {metric}")

        elif mode == "texture":
            if metric == "bhattacharyya":
                return self.bhattacharyya_distance(self.sqrt_texture, query_sig["texture"])
            elif metric == "euclidean":
                return self.euclidean_distance(self.texture_matrix, query_sig["texture"])
            elif metric == "chi_square":
                return self.chi_square_distance(self.texture_matrix, query_sig["texture"])
            elif metric == "cosine":
                return self.cosine_distance(self.texture_matrix, query_sig["texture"])
            else:
                raise ValueError(f"Metrique non supportee : {metric}")

        elif mode == "combined":
            if metric == "bhattacharyya":
                return self.bhattacharyya_distance(self.sqrt_combined, query_sig["combined"])
            elif metric == "euclidean":
                return self.euclidean_distance(self.combined_matrix, query_sig["combined"])
            elif metric == "chi_square":
                return self.chi_square_distance(self.combined_matrix, query_sig["combined"])
            elif metric == "cosine":
                return self.cosine_distance(self.combined_matrix, query_sig["combined"])
            else:
                raise ValueError(f"Metrique non supportee : {metric}")

        elif mode == "hybrid":
            # Normalisation des poids
            tot_w = color_weight + texture_weight
            w_c = color_weight / tot_w if tot_w > 0 else 0.5
            w_t = texture_weight / tot_w if tot_w > 0 else 0.5

            if metric == "bhattacharyya":
                d_c = self.bhattacharyya_distance(self.sqrt_color, query_sig["color"])
                d_t = self.bhattacharyya_distance(self.sqrt_texture, query_sig["texture"])
            elif metric == "euclidean":
                d_c = self.euclidean_distance(self.color_matrix, query_sig["color"])
                d_t = self.euclidean_distance(self.texture_matrix, query_sig["texture"])
            elif metric == "chi_square":
                d_c = self.chi_square_distance(self.color_matrix, query_sig["color"])
                d_t = self.chi_square_distance(self.texture_matrix, query_sig["texture"])
            elif metric == "cosine":
                d_c = self.cosine_distance(self.color_matrix, query_sig["color"])
                d_t = self.cosine_distance(self.texture_matrix, query_sig["texture"])
            else:
                raise ValueError(f"Metrique non supportee : {metric}")

            return w_c * d_c + w_t * d_t

        else:
            raise ValueError(f"Mode non supporte : {mode}")

    def search(
        self,
        query_image: Union[str, Path, bytes, np.ndarray],
        top_k: int = 10,
        metric: str = "bhattacharyya",
        mode: str = "hybrid",
        color_weight: float = DEFAULT_COLOR_WEIGHT,
        texture_weight: float = DEFAULT_TEXTURE_WEIGHT,
        query_category: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Recherche les `top_k` images les plus similaires a l'image requete.
        Retourne les resultats ordonnes avec leurs scores, chemins et informations.
        """
        start_time = time.time()

        # 1. Pretraitement
        prep_data = self.preprocessor.preprocess(query_image)
        if prep_data is None:
            raise ValueError("Impossible de charger ou pretraitement l'image requete.")

        # 2. Extraction des caracteristiques
        query_sig = self.extractor.extract_signature(prep_data)

        # 3. Calcul des distances
        distances = self.compute_distance(
            query_sig=query_sig,
            metric=metric,
            mode=mode,
            color_weight=color_weight,
            texture_weight=texture_weight
        )

        # 4. Classement (tri par distance croissante)
        sorted_indices = np.argsort(distances)[:top_k]

        search_time = (time.time() - start_time) * 1000.0  # en ms

        results = []
        matching_count = 0

        for rank, idx in enumerate(sorted_indices, start=1):
            meta = self.metadata[idx]
            dist = float(distances[idx])

            # Estimation d'un pourcentage de similarite
            if metric in ("bhattacharyya", "cosine"):
                sim_pct = max(0.0, min(100.0, (1.0 - dist) * 100.0))
            else:
                sim_pct = max(0.0, min(100.0, 100.0 / (1.0 + dist)))

            is_match = False
            if query_category:
                is_match = (meta["category"].lower() == query_category.lower())
                if is_match:
                    matching_count += 1

            full_path = str(self.data_dir / meta["path"])

            results.append({
                "rank": rank,
                "id": meta["id"],
                "distance": round(dist, 5),
                "similarity_percent": round(sim_pct, 2),
                "path": meta["path"],
                "full_path": full_path,
                "category": meta["category"],
                "filename": meta["filename"],
                "is_match": is_match
            })

        precision = (matching_count / top_k) if query_category and top_k > 0 else None

        return {
            "query_category": query_category,
            "metric": metric,
            "mode": mode,
            "top_k": top_k,
            "color_weight": color_weight,
            "texture_weight": texture_weight,
            "search_time_ms": round(search_time, 2),
            "precision": precision,
            "results": results,
            "query_signature": query_sig
        }
