# hybrid_pipeline.py
from data_loader import get_dataloaders
from cnn_model import SimpleCNN
from feature_extractor import extract_features
from classical_models import train_classical_models
from config import *
from utils import ensure_dir, save_cnn_model

import torch

def run_hybrid_pipeline():
    ensure_dir(MODEL_DIR)

    # Load Data
    train_dl, test_dl, class_names = get_dataloaders(TRAIN_DIR, TEST_DIR, IMG_SIZE, BATCH_SIZE)

    # Load and train CNN
    device = torch.device(DEVICE)
    cnn = SimpleCNN(output_features=FEATURE_DIM).to(device)

    # (Assume pretrained or add training loop here)
    save_cnn_model(cnn, os.path.join(MODEL_DIR, "cnn.pth"))

    # Extract features
    X_train, y_train = extract_features(cnn, train_dl, device)
    X_test, y_test = extract_features(cnn, test_dl, device)

    # Train and evaluate classical models
    results = train_classical_models(X_train, y_train, X_test, y_test, MODEL_DIR, class_names)
    return results
