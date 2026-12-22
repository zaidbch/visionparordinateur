"""
Module de Visualisation Graphique (Visualizer Module)
Genere des grilles comparatives des requetes et des resultats avec Matplotlib.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.config import EXPORTS_DIR


class SearchVisualizer:
    """
    Cree des planches visuelles claires pour afficher l'image requete
    et les images les plus similaires retournees.
    """

    @staticmethod
    def plot_search_results(
        search_result: Dict[str, Any],
        query_image_path: str,
        save_path: Optional[str] = None,
        show: bool = False
    ) -> str:
        """
        Affiche une grille contenant :
        - L'image requete avec son label
        - Les N images les plus similaires avec rang, distance, similarite % et bordure de validation.
        """
        results = search_result["results"]
        top_k = len(results)
        query_cat = search_result.get("query_category", "Inconnue")
        metric = search_result.get("metric", "Distance")

        # Charger l'image requete
        q_img = cv2.imread(str(query_image_path))
        if q_img is not None:
            q_img = cv2.cvtColor(q_img, cv2.COLOR_BGR2RGB)
        else:
            q_img = np.zeros((128, 128, 3), dtype=np.uint8)

        # Grille : 1 colonne pour la requete, le reste pour les resultats
        cols = min(6, top_k + 1)
        rows = int(np.ceil((top_k + 1) / cols))

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.4))
        axes = np.array(axes).reshape(-1)

        # 1. Image requete
        axes[0].imshow(q_img)
        axes[0].set_title(f"REQUETE\nClasse: {query_cat}", fontsize=11, fontweight="bold", color="blue")
        axes[0].axis("off")
        for spine in axes[0].spines.values():
            spine.set_edgecolor("blue")
            spine.set_linewidth(3)
            spine.set_visible(True)

        # 2. Resultats
        for i, res in enumerate(results, start=1):
            ax = axes[i]
            img_bgr = cv2.imread(res["full_path"])
            if img_bgr is not None:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            else:
                img_rgb = np.zeros((128, 128, 3), dtype=np.uint8)

            ax.imshow(img_rgb)
            is_match = res["is_match"]
            border_color = "#28a745" if is_match else ("#dc3545" if query_cat != "Inconnue" else "#6c757d")

            title_text = f"#{res['rank']} - {res['category']}\nDist: {res['distance']:.3f} ({res['similarity_percent']}%)"
            ax.set_title(title_text, fontsize=9, color=border_color, fontweight="semibold")
            ax.axis("off")

            # Dessiner la bordure coloree
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(3)
                spine.set_visible(True)

        # Cacher les axes vides restants
        for j in range(top_k + 1, len(axes)):
            axes[j].axis("off")

        plt.suptitle(
            f"Image Search by Visual Similarity (Sujet 13)\nMetrique: {metric.upper()} | Temps: {search_result.get('search_time_ms', 0):.1f} ms",
            fontsize=13,
            fontweight="bold",
            y=0.98
        )
        plt.tight_layout()

        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out_file = save_path or str(EXPORTS_DIR / f"search_{int(search_result.get('search_time_ms', 0))}.png")
        plt.savefig(out_file, dpi=150, bbox_inches="tight")

        if show:
            plt.show()
        plt.close(fig)

        return out_file
