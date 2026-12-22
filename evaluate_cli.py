"""
Script d'Evaluation Quantitative du Systeme CBIR (Benchmark)
Usage :
    python evaluate_cli.py --samples 50 --k 10
"""

import argparse
import sys
from pathlib import Path

# Ajouter le répertoire racine au PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.evaluator import CBIREvaluator


def main():
    parser = argparse.ArgumentParser(description="Evaluation quantitative du systeme CBIR (Sujet 13)")
    parser.add_argument("--samples", type=int, default=50, help="Nombre de requetes aleatoires a tester (defaut: 50).")
    parser.add_argument("--k", type=int, default=10, help="Top-K pour le calcul de Precision@K (defaut: 10).")
    args = parser.parse_args()

    print("=" * 70)
    print(" SUJET 13 : EVALUATION QUANTITATIVE (PRECISION, RECALL, mAP)")
    print("=" * 70)

    evaluator = CBIREvaluator()
    results = evaluator.benchmark(
        num_samples=args.samples,
        k=args.k,
        metrics=["bhattacharyya", "euclidean", "chi_square", "cosine"],
        modes=["hybrid", "color", "texture"]
    )

    print("\n" + "=" * 70)
    print(f" TABLEAU COMPARATIF DES PERFORMANCES (Top-{args.k}) :")
    print("=" * 70)
    print(f"{'Metrique':<15} {'Mode':<10} {'Precision@K':<14} {'Recall@K':<12} {'mAP':<10} {'Temps/req'}")
    print("-" * 70)

    for metric, modes_dict in results.items():
        for mode, scores in modes_dict.items():
            p = f"{scores['mean_p_at_k'] * 100:.2f}%"
            r = f"{scores['mean_r_at_k'] * 100:.2f}%"
            map_score = f"{scores['mAP']:.4f}"
            t = f"{scores['avg_time_ms']:.1f} ms"
            print(f"{metric.upper():<15} {mode:<10} {p:<14} {r:<12} {map_score:<10} {t}")
    print("=" * 70)


if __name__ == "__main__":
    main()
