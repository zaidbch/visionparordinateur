"""
Script d'Indexation du Dataset Caltech-101 (Phase 3 : Apprentissage / Indexation)
Usage :
    python index_dataset.py [--limit N] [--workers W]
"""

import argparse
import sys
from pathlib import Path

# Ajouter le répertoire racine au PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.indexer import DatasetIndexer
from src.config import DATA_DIR, INDEX_FILE, METADATA_FILE


def main():
    parser = argparse.ArgumentParser(description="Indexation de la base d'images Caltech 101 pour CBIR.")
    parser.add_argument("--limit", type=int, default=None, help="Nombre maximal d'images a indexer (pour test rapide).")
    parser.add_argument("--workers", type=int, default=None, help="Nombre de processus de travailleur paralleles.")
    args = parser.parse_args()

    print("=" * 60)
    print(" SUJET 13 : IMAGE SEARCH BY VISUAL SIMILARITY (CALTECH-101)")
    print(" Phase 3 : Indexation et Construction de la Matrice de Reference")
    print("=" * 60)

    indexer = DatasetIndexer(
        data_dir=DATA_DIR,
        index_file=INDEX_FILE,
        metadata_file=METADATA_FILE
    )

    summary = indexer.build_index(max_workers=args.workers, limit=args.limit)

    print("\n" + "=" * 60)
    print(" RECAPITULATIF DE L'INDEXATION :")
    print(f" - Nombre total d'images : {summary['total_images']}")
    print(f" - Nombre de classes     : {summary['total_categories']}")
    print(f" - Dimension Couleur HSV : {summary['color_dim']}")
    print(f" - Dimension Texture     : {summary['texture_dim']}")
    print(f" - Dimension Totale      : {summary['combined_dim']}")
    print(f" - Duree de traitement   : {summary['duration_seconds']:.2f} s ({summary['fps']:.1f} images/s)")
    print("=" * 60)


if __name__ == "__main__":
    main()
