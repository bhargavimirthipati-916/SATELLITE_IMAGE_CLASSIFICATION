"""Central configuration for the Satellite Image Classification project."""

from pathlib import Path

# Base workspace directory
BASE_DIR = Path(__file__).resolve().parent

# Data, model, and upload directories
DATASET_DIR = BASE_DIR / "dataset"
EUROSAT_BASE_DIR = DATASET_DIR / "eurosat"
EUROSAT_DIR = EUROSAT_BASE_DIR / "2750"
SPLIT_MANIFEST_PATH = DATASET_DIR / "splits.json"
MODEL_DIR = BASE_DIR / "model"
UPLOAD_DIR = BASE_DIR / "uploads"

# PyTorch / MobileNetV2 model configuration
MODEL_ARCHITECTURE = "mobilenet_v2"
DEFAULT_MODEL_FILENAME = "mobilenetv2_eurosat.pth"
MODEL_PATH = MODEL_DIR / DEFAULT_MODEL_FILENAME

# Image preprocessing, normalization, and training defaults
IMAGE_SIZE = (224, 224)
IMAGE_CHANNELS = 3
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
VALIDATION_SPLIT = VAL_SPLIT
RANDOM_SEED = 42

# Official EuroSAT RGB classes (10 classes in ImageFolder alphabetical order)
CLASS_NAMES: list[str] = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]
NUM_CLASSES = len(CLASS_NAMES)

# Flask web server and upload configuration
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "tif", "tiff", "webp"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB
FLASK_HOST = "127.0.0.1"
FLASK_PORT = 5000
FLASK_DEBUG = True


def ensure_directories() -> None:
    """Ensure required runtime directories exist."""
    for directory in (DATASET_DIR, MODEL_DIR, UPLOAD_DIR):
        directory.mkdir(parents=True, exist_ok=True)
