import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "caltech-101"
INDEX_DIR = BASE_DIR / "index"
INDEX_FILE = INDEX_DIR / "features.npz"
METADATA_FILE = INDEX_DIR / "metadata.json"
EXPORTS_DIR = BASE_DIR / "exports"

# Preprocessing settings
TARGET_SIZE = (128, 128)  # (width, height) for uniform resizing

# Color feature settings (HSV 3D histogram)
# H (Hue): [0, 180), S (Saturation): [0, 256), V (Value): [0, 256)
H_BINS = 8
S_BINS = 4
V_BINS = 4
COLOR_DIM = H_BINS * S_BINS * V_BINS  # 128 dimensions

# Texture feature settings
GLCM_LEVELS = 16  # Gray-level quantization for GLCM
LBP_BINS = 256    # Standard 8-neighborhood LBP histogram

# Default weights for composite distance
DEFAULT_COLOR_WEIGHT = 0.65
DEFAULT_TEXTURE_WEIGHT = 0.35

# Supported similarity metrics
METRICS = [
    "bhattacharyya",
    "euclidean",
    "chi_square",
    "cosine"
]
