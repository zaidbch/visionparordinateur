"""
Script de construction de l'index CNN Deep Learning.
Indexe toutes les images Caltech-101 avec EfficientNetB0 (ImageNet weights).
Génère index/cnn_features.npz et index/cnn_metadata.json.

Usage:
    python index_cnn.py
    python index_cnn.py --batch_size 64
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import sys
import json
import time
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

from src.config import DATA_DIR, INDEX_DIR
from src.cnn_extractor import extract_cnn_batch

CNN_INDEX_FILE = INDEX_DIR / "cnn_features.npz"
CNN_METADATA_FILE = INDEX_DIR / "cnn_metadata.json"


def scan_dataset(data_dir: Path):
    """Scanne le dataset Caltech-101 et retourne la liste triée des images."""
    valid_ext = {".jpg", ".jpeg", ".png", ".bmp"}
    tasks = []
    img_id = 0
    for category_dir in sorted(data_dir.iterdir()):
        if not category_dir.is_dir():
            continue
        cat = category_dir.name
        for file_path in sorted(category_dir.iterdir()):
            if file_path.suffix.lower() in valid_ext:
                rel_path = f"{cat}/{file_path.name}"
                tasks.append({
                    "id": img_id,
                    "full_path": str(file_path),
                    "path": rel_path,
                    "category": cat,
                    "filename": file_path.name
                })
                img_id += 1
    return tasks


def build_cnn_index(batch_size: int = 32):
    print("=" * 60)
    print("  CBIR CNN - Construction de l'index EfficientNetB0")
    print("=" * 60)

    tasks = scan_dataset(DATA_DIR)
    total = len(tasks)
    print(f"[*] {total} images trouvées dans {DATA_DIR}")

    # Warm-up du modèle
    print("[*] Chargement du modèle EfficientNetB0 (ImageNet weights)...")
    from src.cnn_extractor import _get_model
    _get_model()
    print("[+] Modèle prêt.")

    image_paths = [t["full_path"] for t in tasks]

    print(f"[*] Extraction des embeddings (batch_size={batch_size})...")
    start = time.time()

    # Traitement par batches avec barre de progression
    all_embeddings = np.zeros((total, 1280), dtype=np.float32)
    from tensorflow.keras.applications.efficientnet import preprocess_input
    from src.cnn_extractor import _model
    import cv2

    model, preprocess_fn = _get_model()

    pbar = tqdm(total=total, desc="Indexation CNN", unit="img")
    for batch_start in range(0, total, batch_size):
        batch_tasks = tasks[batch_start: batch_start + batch_size]
        batch_imgs = []
        valid_local = []

        for local_i, task in enumerate(batch_tasks):
            path_str = task["full_path"]
            try:
                data = np.fromfile(path_str, dtype=np.uint8)
                img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            except Exception:
                img_bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)

            if img_bgr is None:
                pbar.update(1)
                continue

            if len(img_bgr.shape) == 2:
                img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
            elif img_bgr.shape[2] == 4:
                img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
            batch_imgs.append(img_resized.astype(np.float32))
            valid_local.append(batch_start + local_i)

        if batch_imgs:
            batch_array = np.stack(batch_imgs, axis=0)
            batch_array = preprocess_fn(batch_array)
            embeddings = model.predict(batch_array, verbose=0)

            # Normalisation L2
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-10)
            embeddings = embeddings / norms

            for local_j, global_i in enumerate(valid_local):
                all_embeddings[global_i] = embeddings[local_j]

        pbar.update(len(batch_tasks))

    pbar.close()
    elapsed = time.time() - start
    fps = total / elapsed if elapsed > 0 else 0
    print(f"[+] Extraction terminée : {total} images en {elapsed:.1f}s ({fps:.1f} img/s)")

    # Sauvegarde
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CNN_INDEX_FILE, features=all_embeddings)

    metadata = [
        {
            "id": t["id"],
            "path": t["path"],
            "category": t["category"],
            "filename": t["filename"]
        }
        for t in tasks
    ]
    with open(CNN_METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    size_mb = os.path.getsize(CNN_INDEX_FILE) / (1024 * 1024)
    print(f"[+] Index CNN sauvegardé :")
    print(f"    - Features : {CNN_INDEX_FILE} ({size_mb:.1f} MB, shape={all_embeddings.shape})")
    print(f"    - Metadata : {CNN_METADATA_FILE}")
    print("=" * 60)
    print("  Indexation CNN terminée avec succès !")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Indexation CNN EfficientNetB0 pour CBIR")
    parser.add_argument("--batch_size", type=int, default=32, help="Taille du batch d'inférence")
    args = parser.parse_args()
    build_cnn_index(batch_size=args.batch_size)
