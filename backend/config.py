import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Flask
    SECRET_KEY = os.getenv("SECRET_KEY", "lung-cancer-detection-secret-key-2024")
    DEBUG = os.getenv("DEBUG", "False").lower() == "true"
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", 5000))

    # CORS
    FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:3000")

    # Anthropic / Claude LLM
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
    LLM_MODEL = "claude-opus-4-5"

    # Model
    MODEL_PATH = os.getenv("MODEL_PATH", "./saved_models/efficientnet_lung.pth")
    NUM_CLASSES = 2
    IMAGE_SIZE = 224
    DEVICE = "cuda"  # auto-detected at runtime

    # CT Preprocessing
    HU_MIN = -1000
    HU_MAX = 400
    LUNG_WINDOW_MIN = -1200
    LUNG_WINDOW_MAX = 600

    # Upload
    UPLOAD_FOLDER = "./uploads"
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50MB
    ALLOWED_EXTENSIONS = {"dcm", "png", "jpg", "jpeg", "npy", "gz"}

    # SHAP
    SHAP_BACKGROUND_SAMPLES = 50
    SHAP_NSAMPLES = 100

    # Dataset
    LIDC_DATA_PATH = os.getenv("LIDC_DATA_PATH", "./data/LIDC-IDRI")
    PROCESSED_DATA_PATH = os.getenv("PROCESSED_DATA_PATH", "./data/processed")

    # Training
    BATCH_SIZE = 32
    EPOCHS = 50
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    TRAIN_SPLIT = 0.7
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15

config = Config()
