"""
Module d'Indexation et d'Apprentissage (Indexing / Learning Module)
Phase 3 : Indexation et stockage des signatures visuelles dans une matrice
de caractéristiques de référence et métadonnées associées.
"""

import os
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from tqdm import tqdm

from src.config import DATA_DIR, INDEX_FILE, METADATA_FILE, TARGET_SIZE
from src.preprocessor import ImagePreprocessor
from src.feature_extractor import FeatureExtractor


def _extract_worker(task: Tuple[int, str, str, str]) -> Optional[Dict[str, Any]]:
    """
    Fonction worker pour l'extraction parallèle multi-processus.
    task: (img_id, full_path, rel_path, category)
    """
    img_id, full_path, rel_path, category = task
    try:
        prep = ImagePreprocessor(target_size=TARGET_SIZE)
        extractor = FeatureExtractor()

        processed = prep.preprocess(full_path)
        if processed is None:
            return None

        signatures = extractor.extract_signature(processed)
        return {
            "id": img_id,
            "path": rel_path,
            "category": category,
            "filename": os.path.basename(full_path),
            "orig_shape": list(processed["orig_shape"]),
            "color": signatures["color"],
            "texture": signatures["texture"],
            "combined": signatures["combined"]
        }
    except Exception as e:
        return None


class DatasetIndexer:
    """
    Scanne la base d'images Caltech 101, extrait les signatures visuelles
    en parallèle et sauvegarde la matrice de caractéristiques de référence.
    """

    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        index_file: Path = INDEX_FILE,
        metadata_file: Path = METADATA_FILE
    ):
        self.data_dir = Path(data_dir)
        self.index_file = Path(index_file)
        self.metadata_file = Path(metadata_file)

    def scan_dataset(self) -> List[Tuple[int, str, str, str]]:
        """
        Scanne le dossier du dataset et retourne la liste des tâches d'images.
        Format : (id, full_path, rel_path, category)
        """
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
        tasks = []
        img_id = 0

        # Parcourir chaque classe du dossier
        for category_dir in sorted(self.data_dir.iterdir()):
            if not category_dir.is_dir():
                continue
            category_name = category_dir.name
            for file_path in sorted(category_dir.iterdir()):
                if file_path.suffix.lower() in valid_extensions:
                    rel_path = f"{category_name}/{file_path.name}"
                    tasks.append((img_id, str(file_path), rel_path, category_name))
                    img_id += 1

        return tasks

    def build_index(self, max_workers: Optional[int] = None, limit: Optional[int] = None) -> Dict[str, Any]:
        """
        Construit l'index de référence en extrayant les caractéristiques de toutes les images
        via un pool de processus parallèles.
        """
        tasks = self.scan_dataset()
        if limit and limit > 0:
            tasks = tasks[:limit]

        total_images = len(tasks)
        print(f"[*] Demarrage de l'indexation de {total_images} images depuis {self.data_dir}...")
        start_time = time.time()

        results = []
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_task = {executor.submit(_extract_worker, t): t for t in tasks}
            with tqdm(total=total_images, desc="Extraction des signatures", unit="img") as pbar:
                for future in as_completed(future_to_task):
                    res = future.result()
                    if res is not None:
                        results.append(res)
                    pbar.update(1)

        # Trier par ID pour préserver l'ordre
        results.sort(key=lambda x: x["id"])
        indexed_count = len(results)
        elapsed = time.time() - start_time
        fps = indexed_count / elapsed if elapsed > 0 else 0

        print(f"[+] Extraction terminee : {indexed_count}/{total_images} images indexees en {elapsed:.2f}s ({fps:.1f} img/s).")

        # Construction des matrices de caractéristiques
        color_matrix = np.array([r["color"] for r in results], dtype=np.float32)
        texture_matrix = np.array([r["texture"] for r in results], dtype=np.float32)
        combined_matrix = np.array([r["combined"] for r in results], dtype=np.float32)

        # Métadonnées
        metadata = [
            {
                "id": i,
                "path": r["path"],
                "category": r["category"],
                "filename": r["filename"],
                "orig_shape": r["orig_shape"]
            }
            for i, r in enumerate(results)
        ]

        # Sauvegarde
        self.save_index(color_matrix, texture_matrix, combined_matrix, metadata)

        categories = sorted(list(set(m["category"] for m in metadata)))
        summary = {
            "total_images": indexed_count,
            "total_categories": len(categories),
            "color_dim": color_matrix.shape[1],
            "texture_dim": texture_matrix.shape[1],
            "combined_dim": combined_matrix.shape[1],
            "duration_seconds": elapsed,
            "fps": fps
        }
        return summary

    def save_index(
        self,
        color_matrix: np.ndarray,
        texture_matrix: np.ndarray,
        combined_matrix: np.ndarray,
        metadata: List[Dict[str, Any]]
    ):
        """Sauvegarde les matrices numpy compressées et le fichier de métadonnées JSON."""
        self.index_file.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_file.parent.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            self.index_file,
            color=color_matrix,
            texture=texture_matrix,
            combined=combined_matrix
        )

        with open(self.metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        print(f"[+] Index sauvegarde avec succes :")
        print(f"    - Matrices : {self.index_file} ({os.path.getsize(self.index_file) / (1024*1024):.2f} MB)")
        print(f"    - Metadonnees : {self.metadata_file} ({os.path.getsize(self.metadata_file) / 1024:.2f} KB)")

    @classmethod
    def load_index(cls, index_file: Path = INDEX_FILE, metadata_file: Path = METADATA_FILE) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
        """Charge l'index et les métadonnées depuis le disque."""
        if not os.path.exists(index_file) or not os.path.exists(metadata_file):
            raise FileNotFoundError(f"Index introuvable : {index_file} ou {metadata_file}. Veuillez lancer l'indexation d'abord.")

        with np.load(index_file) as data:
            matrices = {
                "color": data["color"],
                "texture": data["texture"],
                "combined": data["combined"]
            }

        with open(metadata_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        return matrices, metadata
