"""
Application Web Interactive CBIR (Content-Based Image Retrieval)
Projet Vision par Ordinateur - Sujet 13

Deux moteurs distincts, choisis explicitement à chaque requête :
- classique : HSV, texture LBP+GLCM, hybride ou vecteur concaténé,
  avec Bhattacharyya, Euclidienne, Chi-deux ou Cosinus ;
- CNN : embeddings EfficientNetB0 comparés par distance cosinus.
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['KERAS_HOME'] = str(os.path.expanduser('~') + '\\.keras')

import time
import random
from pathlib import Path
from typing import Dict, Any

from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import cv2
import numpy as np

from src.config import (
    DATA_DIR,
    INDEX_FILE,
    METADATA_FILE,
    DEFAULT_COLOR_WEIGHT,
    DEFAULT_TEXTURE_WEIGHT,
    METRICS,
)
from src.searcher import SimilaritySearcher
from src.preprocessor import ImagePreprocessor
from src.feature_extractor import FeatureExtractor

# --- Chemins de l'index CNN ---
INDEX_DIR = Path(__file__).resolve().parent / "index"
CNN_INDEX_FILE = INDEX_DIR / "cnn_features.npz"
CNN_METADATA_FILE = INDEX_DIR / "cnn_metadata.json"

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = Path(__file__).resolve().parent / "uploads"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max
app.config["UPLOAD_FOLDER"].mkdir(exist_ok=True)

# --- Initialisation du moteur de recherche ---
print("[*] Chargement du moteur de recherche CBIR...")

# Toujours charger l'ancien moteur (pour les catégories / metadata)
classic_searcher = SimilaritySearcher(INDEX_FILE, METADATA_FILE, DATA_DIR)
preprocessor = ImagePreprocessor()
extractor = FeatureExtractor()
print(f"[+] Moteur classique prêt : {classic_searcher.total_images} images.")

# Le moteur CNN est chargé s'il est disponible, mais jamais sélectionné à la place
# du moteur classique : chaque requête indique le moteur à utiliser.
cnn_searcher = None
CNN_AVAILABLE = False
if CNN_INDEX_FILE.exists() and CNN_METADATA_FILE.exists():
    try:
        from src.cnn_searcher import CNNSearcher
        cnn_searcher = CNNSearcher(CNN_INDEX_FILE, CNN_METADATA_FILE, DATA_DIR)
        CNN_AVAILABLE = True
        print(f"[+] Moteur CNN EfficientNetB0 disponible ({cnn_searcher.total_images} images).")
    except Exception as e:
        print(f"[!] Échec du chargement CNN : {e}. Le moteur classique reste disponible.")
else:
    print("[!] Index CNN absent. Le sélecteur CNN restera indisponible (lancez index_cnn.py).")

CLASSIC_MODES = ("hybrid", "color", "texture", "combined")
ENGINE_IDS = ("classic", "cnn")

# Préparer la liste des catégories (depuis le moteur classique toujours complet)
CATEGORIES = sorted(list(set(m["category"] for m in classic_searcher.metadata)))
CLASS_TO_IMAGES: Dict[str, list] = {}
for m in classic_searcher.metadata:
    CLASS_TO_IMAGES.setdefault(m["category"], []).append(m["path"])

print("[+] Interface prête. Moteur par défaut : Classique HSV+LBP+GLCM.")
print(f"[+] Moteur CNN sélectionnable : {'oui' if CNN_AVAILABLE else 'non'}.")
print(f"[+] {len(CATEGORIES)} catégories disponibles.")


@app.route("/")
def index():
    return render_template(
        "index.html",
        categories=CATEGORIES,
        total_images=classic_searcher.total_images,
        total_categories=len(CATEGORIES),
        cnn_available=CNN_AVAILABLE,
        cnn_images=cnn_searcher.total_images if cnn_searcher is not None else 0,
    )


@app.route("/dataset-image/<path:subpath>")
def serve_dataset_image(subpath):
    """Sert une image directement depuis le dossier Caltech-101."""
    return send_from_directory(DATA_DIR, subpath)


@app.route("/upload-image/<filename>")
def serve_uploaded_image(filename):
    """Sert une image uploadée par l'utilisateur."""
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/api/category-images/<category>")
def get_category_images(category):
    """Renvoie des exemples d'images d'une catégorie."""
    images = CLASS_TO_IMAGES.get(category, [])
    samples = images[:18]
    return jsonify({"category": category, "images": samples, "total": len(images)})


@app.route("/api/random-image")
def get_random_image():
    """Renvoie une image aléatoire de la base."""
    item = random.choice(classic_searcher.metadata)
    return jsonify({
        "id": item["id"],
        "path": item["path"],
        "category": item["category"],
        "filename": item["filename"]
    })


@app.route("/api/engine-status")
def engine_status():
    """Décrit les moteurs sélectionnables. Aucun n'est imposé automatiquement."""
    engines = [
        {
            "id": "classic",
            "label": "Classique HSV+LBP+GLCM",
            "metrics": list(METRICS),
            "modes": list(CLASSIC_MODES),
            "total_images": classic_searcher.total_images,
        }
    ]
    if CNN_AVAILABLE and cnn_searcher is not None:
        engines.append({
            "id": "cnn",
            "label": "CNN EfficientNetB0",
            "metric": "cosine",
            "total_images": cnn_searcher.total_images,
        })
    return jsonify({
        "auto_select_cnn": False,
        "default_engine": "classic",
        "cnn_available": CNN_AVAILABLE,
        "classic_available": True,
        "engines": engines,
        "total_images": classic_searcher.total_images,
        "cnn_index_exists": CNN_INDEX_FILE.exists(),
        "cnn_images": cnn_searcher.total_images if cnn_searcher is not None else 0,
    })


def _form_int(name: str, default: int) -> int:
    raw = request.form.get(name, None)
    if raw is None or str(raw).strip() == "":
        return default
    return int(raw)


def _form_float(name: str, default: float) -> float:
    raw = request.form.get(name, None)
    if raw is None or str(raw).strip() == "":
        return default
    value = float(raw)
    if not np.isfinite(value) or value < 0:
        raise ValueError(name)
    return value


@app.route("/api/search", methods=["POST"])
def search_api():
    """Effectue la recherche d'images par similarité visuelle."""
    engine = (request.form.get("engine") or "classic").strip().lower()
    if engine not in ENGINE_IDS:
        return jsonify({
            "error": "Moteur inconnu. Valeurs acceptées : classic, cnn."
        }), 400

    try:
        top_k = _form_int("top_k", 10)
    except ValueError:
        return jsonify({"error": "top_k doit être un entier."}), 400
    if top_k < 1:
        return jsonify({"error": "top_k doit être supérieur ou égal à 1."}), 400

    metric = (request.form.get("metric") or "bhattacharyya").strip().lower()
    mode = (request.form.get("mode") or "hybrid").strip().lower()
    try:
        color_weight = _form_float("color_weight", DEFAULT_COLOR_WEIGHT)
        texture_weight = _form_float("texture_weight", DEFAULT_TEXTURE_WEIGHT)
    except ValueError:
        return jsonify({"error": "Les pondérations doivent être des nombres positifs."}), 400

    if engine == "classic":
        if metric not in METRICS:
            return jsonify({
                "error": "Métrique inconnue pour le moteur classique.",
                "metrics": list(METRICS),
            }), 400
        if mode not in CLASSIC_MODES:
            return jsonify({
                "error": "Signature inconnue pour le moteur classique.",
                "modes": list(CLASSIC_MODES),
            }), 400
    elif not CNN_AVAILABLE or cnn_searcher is None:
        return jsonify({
            "error": "Le moteur CNN n'est pas disponible. Lancez index_cnn.py pour construire l'index."
        }), 400

    query_category = None
    query_image_source = None
    query_display_url = None

    # Cas 1 : Image uploadée
    if "file" in request.files and request.files["file"].filename != "":
        file = request.files["file"]
        filename = secure_filename(file.filename)
        timestamp = int(time.time() * 1000)
        saved_name = f"{timestamp}_{filename}"
        save_path = app.config["UPLOAD_FOLDER"] / saved_name
        file.save(save_path)
        query_image_source = str(save_path)
        query_display_url = f"/upload-image/{saved_name}"
        query_category = None

    # Cas 2 : Image sélectionnée dans la base
    elif "image_path" in request.form and request.form["image_path"] != "":
        rel_path = request.form["image_path"]
        query_image_source = str(DATA_DIR / rel_path)
        query_display_url = f"/dataset-image/{rel_path}"
        parts = rel_path.replace("\\", "/").split("/")
        if len(parts) >= 2:
            query_category = parts[0]
    else:
        return jsonify({"error": "Aucune image fournie."}), 400

    try:
        # Prétraitement pour l'affichage de la signature visuelle
        prep = preprocessor.preprocess(query_image_source)
        if prep is None:
            return jsonify({"error": "Échec de lecture de l'image requête."}), 400

        haralick = extractor.compute_glcm_features(prep["gray"])
        hsv_mean = [
            float(np.mean(prep["hsv"][:, :, 0])),
            float(np.mean(prep["hsv"][:, :, 1])),
            float(np.mean(prep["hsv"][:, :, 2]))
        ]

        # Les deux moteurs restent séparés : la requête choisit exactement l'un d'eux.
        applied_weights = None
        if engine == "cnn":
            res = cnn_searcher.search(
                query_source=query_image_source,
                top_k=top_k,
                query_category=query_category
            )
            active_metric = "cosine"
            active_mode = "EfficientNetB0"
        else:
            res = classic_searcher.search(
                query_image=query_image_source,
                top_k=top_k,
                metric=metric,
                mode=mode,
                color_weight=color_weight,
                texture_weight=texture_weight,
                query_category=query_category
            )
            active_metric = metric
            active_mode = mode
            if mode == "hybrid":
                applied_weights = {
                    "color_weight": color_weight,
                    "texture_weight": texture_weight,
                }

        payload = {
            "status": "success",
            "query_category": query_category,
            "query_image_url": query_display_url,
            "engine": engine,
            "metric": active_metric,
            "mode": active_mode,
            "top_k": top_k,
            "search_time_ms": res["search_time_ms"],
            "precision": res["precision"],
            "hsv_mean": hsv_mean,
            "haralick": {
                "contrast": round(float(haralick[0]), 4),
                "dissimilarity": round(float(haralick[1]), 4),
                "homogeneity": round(float(haralick[2]), 4),
                "energy": round(float(haralick[3]), 4),
                "correlation": round(float(haralick[4]), 4)
            },
            "results": res["results"]
        }
        if applied_weights is not None:
            payload.update(applied_weights)
        return jsonify(payload)

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
