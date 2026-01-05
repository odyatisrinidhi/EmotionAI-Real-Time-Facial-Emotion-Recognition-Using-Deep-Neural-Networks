# utils.py
import os
import torch
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def save_cnn_model(model, path):
    torch.save(model.state_dict(), path)

def load_cnn_model(model_class, path, device='cpu'):
    model = model_class()
    model.load_state_dict(torch.load(path, map_location=device))
    return model

def save_sklearn_model(model, path):
    joblib.dump(model, path)

def load_sklearn_model(path):
    return joblib.load(path)

def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.show()
