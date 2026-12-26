# load the model, guess the terrain, find hazards, give a rough risk score

import cv2
import numpy as np
import torch
from model import UNet

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    model = UNet().to(device)
    model.load_state_dict(torch.load("final_model.pt", map_location=device))
    model.eval()
    return model


def predict(model, photo):
    small = np.array(photo.convert("L").resize((256, 256)))
    x = torch.tensor(small / 255.0, dtype=torch.float32)
    x = x.unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        guess = model(x).argmax(dim=1)[0].cpu().numpy()
    return small, guess


def find_hazards(guess):
    hazard_map = np.full(guess.shape, 255, dtype=np.uint8)   # 255 = not flagged
    regions = []
    for c in [2, 3]:     # 2 = sand, 3 = big rock
        only_this = (guess == c).astype(np.uint8)
        number, labels, stats, centers = cv2.connectedComponentsWithStats(only_this)
        for i in range(1, number):     # 0 is the background
            size = int(stats[i, cv2.CC_STAT_AREA])
            if size >= 100:
                hazard_map[labels == i] = c
                regions.append((c, size))
    return hazard_map, regions


def risk_score(guess):
    sand = np.sum(guess == 2) / guess.size * 100
    rock = np.sum(guess == 3) / guess.size * 100
    return round(float(0.5 * sand + 1.0 * rock), 1)
