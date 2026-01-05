# feature_extractor.py
import torch
from tqdm import tqdm

def extract_features(model, dataloader, device):
    model.eval()
    features, labels = [], []
    with torch.no_grad():
        for imgs, lbls in tqdm(dataloader):
            imgs = imgs.to(device)
            outputs = model(imgs)
            features.extend(outputs.cpu().numpy())
            labels.extend(lbls.numpy())
    return features, labels
