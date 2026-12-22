"""
Interface en Ligne de Commande pour la Recherche d'Images (CLI Search)
Usage :
    python search_cli.py --image data/caltech-101/airplanes/image_0001.jpg --top_k 5 --metric bhattacharyya
    python search_cli.py --random --top_k 10 --metric euclidean --plot
"""

import argparse
import random
import sys
from pathlib import Path

# Ajouter le répertoire racine au PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.searcher import SimilaritySearcher
from src.visualizer import SearchVisualizer
from src.config import DEFAULT_COLOR_WEIGHT, DEFAULT_TEXTURE_WEIGHT, EXPORTS_DIR


def main():
    parser = argparse.ArgumentParser(description="Recherche d'images similaires (CBIR) - Sujet 13")
    parser.add_argument("--image", type=str, default=None, help="Chemin de l'image requete.")
    parser.add_argument("--random", action="store_true", help="Choisir une image requete aleatoire dans la base.")
    parser.add_argument("--top_k", type=int, default=10, help="Nombre de resultats a retourner (defaut: 10).")
    parser.add_argument(
        "--metric",
        type=str,
        default="bhattacharyya",
        choices=["bhattacharyya", "euclidean", "chi_square", "cosine"],
        help="Metrique de distance a utiliser (defaut: bhattacharyya)."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid",
        choices=["hybrid", "color", "texture", "combined"],
        help="Mode de signature visuelle (defaut: hybrid)."
    )
    parser.add_argument("--color_weight", type=float, default=DEFAULT_COLOR_WEIGHT, help="Poids de la couleur HSV.")
    parser.add_argument("--texture_weight", type=float, default=DEFAULT_TEXTURE_WEIGHT, help="Poids de la texture.")
    parser.add_argument("--plot", action="store_true", help="Generer et sauvegarder l'image de visualisation comparative.")
    args = parser.parse_args()

    print("=" * 65)
    print(" SUJET 13 : RECHERCHE D'IMAGES PAR SIMILARITE VISUELLE (CBIR)")
    print("=" * 65)

    searcher = SimilaritySearcher()

    query_cat = None
    if args.random or not args.image:
        item = random.choice(searcher.metadata)
        query_path = str(searcher.data_dir / item["path"])
        query_cat = item["category"]
        print(f"[*] Requete aleatoire selectionnee : {query_path} (Classe: {query_cat})")
    else:
        query_path = args.image
        # Essayer de deviner la classe a partir du nom de dossier parent
        p = Path(query_path)
        if p.parent.name in [m["category"] for m in searcher.metadata[:500]]:
            query_cat = p.parent.name
        print(f"[*] Image requete : {query_path}")

    # Execution de la recherche
    res = searcher.search(
        query_image=query_path,
        top_k=args.top_k,
        metric=args.metric,
        mode=args.mode,
        color_weight=args.color_weight,
        texture_weight=args.texture_weight,
        query_category=query_cat
    )

    print(f"\n[+] Parametres : Metrique = {args.metric.upper()} | Mode = {args.mode} | Top-K = {args.top_k}")
    print(f"[+] Temps de calcul : {res['search_time_ms']:.2f} ms")
    if res["precision"] is not None:
        print(f"[+] Precision@{args.top_k} : {res['precision'] * 100:.1f}% de correspondances avec la classe '{query_cat}'")

    print("\n--- RESULTATS LES PLUS SIMILAIRES ---")
    print(f"{'Rang':<6} {'Classe':<22} {'Distance':<12} {'Similarite':<12} {'Fichier'}")
    print("-" * 65)
    for r in res["results"]:
        match_flag = "✓ " if r["is_match"] else "  "
        print(f"#{r['rank']:<5} {match_flag}{r['category']:<20} {r['distance']:<12.5f} {r['similarity_percent']:<10.2f}% {r['filename']}")

    if args.plot:
        out_plot = SearchVisualizer.plot_search_results(res, query_path)
        print(f"\n[+] Graphique de resultats enregistre dans : {out_plot}")


if __name__ == "__main__":
    main()
