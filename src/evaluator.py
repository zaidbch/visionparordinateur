"""
Module d'Evaluation Quantitative (Evaluation Benchmark)
Mesure les performances de recherche CBIR :
- Precision@K
- Recall@K
- Mean Average Precision (mAP)
- Comparaison entre Bhattacharyya, Euclidienne, Chi2 et Cosinus
"""

import time
import random
from typing import List, Dict, Any, Optional
import numpy as np

from src.config import DATA_DIR, INDEX_FILE, METADATA_FILE
from src.searcher import SimilaritySearcher


class CBIREvaluator:
    """
    Evalue la precision et le rappel du systeme de recherche par contenu.
    """

    def __init__(self, searcher: Optional[SimilaritySearcher] = None):
        self.searcher = searcher or SimilaritySearcher()
        self.metadata = self.searcher.metadata
        self.data_dir = self.searcher.data_dir

        # Regrouper les IDs par classe
        self.class_to_ids: Dict[str, List[int]] = {}
        for item in self.metadata:
            cat = item["category"]
            self.class_to_ids.setdefault(cat, []).append(item["id"])

    def evaluate_query(
        self,
        query_id: int,
        k: int = 10,
        metric: str = "bhattacharyya",
        mode: str = "hybrid"
    ) -> Dict[str, float]:
        """
        Evalue une requete particuliere (en excluant l'image elle-meme du rang 1).
        """
        meta = self.metadata[query_id]
        cat = meta["category"]
        total_relevant = len(self.class_to_ids[cat]) - 1

        img_path = str(self.data_dir / meta["path"])

        # On demande k + 1 pour exclure l'image requete elle-meme
        search_res = self.searcher.search(
            query_image=img_path,
            top_k=k + 1,
            metric=metric,
            mode=mode,
            query_category=cat
        )

        results = search_res["results"]
        # Filtrer l'image requete si elle apparait en premier
        filtered = [r for r in results if r["id"] != query_id][:k]

        hits = 0
        precisions = []
        for i, r in enumerate(filtered, start=1):
            if r["category"].lower() == cat.lower():
                hits += 1
                precisions.append(hits / i)

        p_at_k = hits / k if k > 0 else 0.0
        r_at_k = hits / total_relevant if total_relevant > 0 else 0.0
        ap = float(np.mean(precisions)) if precisions else 0.0

        return {
            "p_at_k": p_at_k,
            "r_at_k": r_at_k,
            "ap": ap
        }

    def benchmark(
        self,
        num_samples: int = 100,
        k: int = 10,
        metrics: Optional[List[str]] = None,
        modes: Optional[List[str]] = None,
        seed: int = 42
    ) -> Dict[str, Any]:
        """
        Lance une evaluation comparative sur un sous-ensemble aleatoire representatif d'images.
        """
        random.seed(seed)
        all_ids = list(range(len(self.metadata)))
        sample_ids = random.sample(all_ids, min(num_samples, len(all_ids)))

        metrics = metrics or ["bhattacharyya", "euclidean", "chi_square", "cosine"]
        modes = modes or ["hybrid", "color", "texture"]

        results = {}

        print(f"[*] Evaluation sur {len(sample_ids)} requetes de test (Top-{k})...")

        for metric in metrics:
            results[metric] = {}
            for mode in modes:
                t0 = time.time()
                p_list, r_list, ap_list = [], [], []

                for q_id in sample_ids:
                    metrics_q = self.evaluate_query(q_id, k=k, metric=metric, mode=mode)
                    p_list.append(metrics_q["p_at_k"])
                    r_list.append(metrics_q["r_at_k"])
                    ap_list.append(metrics_q["ap"])

                elapsed = time.time() - t0
                results[metric][mode] = {
                    "mean_p_at_k": round(float(np.mean(p_list)), 4),
                    "mean_r_at_k": round(float(np.mean(r_list)), 4),
                    "mAP": round(float(np.mean(ap_list)), 4),
                    "total_time_s": round(elapsed, 2),
                    "avg_time_ms": round((elapsed / len(sample_ids)) * 1000.0, 2)
                }
                print(f"  - [{metric.upper()} | {mode}] : P@{k} = {results[metric][mode]['mean_p_at_k']*100:.1f}%, mAP = {results[metric][mode]['mAP']:.4f} ({results[metric][mode]['avg_time_ms']:.1f} ms/req)")

        return results
