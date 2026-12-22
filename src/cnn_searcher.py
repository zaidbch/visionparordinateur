"""
Moteur de Recherche CNN - Similarity Searcher basé sur EfficientNetB0.
Utilise la distance cosinus sur les embeddings L2-normalisés (= produit scalaire).
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import json
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Union, Optional

from src.config import DATA_DIR, INDEX_DIR
from src.cnn_extractor import extract_cnn_feature

CNN_INDEX_FILE = INDEX_DIR / "cnn_features.npz"
CNN_METADATA_FILE = INDEX_DIR / "cnn_metadata.json"


class CNNSearcher:
    """
    Moteur CBIR basé sur des embeddings CNN EfficientNetB0.
    La recherche utilise la similarité cosinus (dot product sur vecteurs L2-normalisés).
    """

    def __init__(
        self,
        index_file: Path = CNN_INDEX_FILE,
        metadata_file: Path = CNN_METADATA_FILE,
        data_dir: Path = DATA_DIR
    ):
        self.data_dir = Path(data_dir)

        if not index_file.exists() or not metadata_file.exists():
            raise FileNotFoundError(
                f"Index CNN introuvable. Lancez d'abord : python index_cnn.py\n"
                f"  Cherché : {index_file}"
            )

        print("[CNN] Chargement de l'index CNN...")
        with np.load(index_file) as data:
            self.feature_matrix = data["features"]  # (N, 1280), déjà L2-normalisé

        with open(metadata_file, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.total_images = len(self.metadata)
        print(f"[CNN] Index chargé : {self.total_images} images, dim={self.feature_matrix.shape[1]}")

    def search(
        self,
        query_source: Union[str, Path, bytes, np.ndarray],
        top_k: int = 10,
        query_category: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Recherche les top_k images les plus similaires.
        
        Returns dict avec: results, search_time_ms, precision, etc.
        """
        start_time = time.time()

        # Extraction de l'embedding query
        query_emb = extract_cnn_feature(query_source)
        if query_emb is None:
            raise ValueError("Impossible d'extraire les caractéristiques de l'image requête.")

        # Similarité cosinus = dot product (vecteurs L2-normalisés)
        similarities = np.dot(self.feature_matrix, query_emb)  # (N,)

        # Trier par similarité décroissante (les plus similaires en premier)
        sorted_indices = np.argsort(similarities)[::-1][:top_k]

        search_time = (time.time() - start_time) * 1000.0

        results = []
        matching_count = 0

        for rank, idx in enumerate(sorted_indices, start=1):
            meta = self.metadata[idx]
            sim = float(similarities[idx])
            dist = 1.0 - sim  # Distance cosinus ∈ [0, 2]

            sim_pct = max(0.0, min(100.0, sim * 100.0))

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
            "metric": "cosine_cnn",
            "mode": "EfficientNetB0",
            "top_k": top_k,
            "search_time_ms": round(search_time, 2),
            "precision": precision,
            "results": results
        }
