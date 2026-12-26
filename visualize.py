import numpy as np

names = {0: "soil", 1: "bedrock", 2: "sand", 3: "big rock"}

colors = np.array([
    [194, 178, 128],   # soil
    [120, 120, 120],   # bedrock
    [200, 120, 60],    # sand
    [60, 60, 200],     # big rock
], dtype=np.uint8)


def color_mask(mask):
    
    h, w = mask.shape
    pic = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(4):
        pic[mask == c] = colors[c]
    return pic


def percentages(mask):
    # 255 means "no label", so only count the other pixels
    total = np.sum(mask != 255)
    if total == 0:
        return [0, 0, 0, 0]
    result = []
    for c in range(4):
        count = np.sum(mask == c)
        result.append(float(count / total * 100))   
    return result


def overlay(photo, mask, alpha=0.5):
    pic = color_mask(mask)
    out = photo.copy()
    has_label = mask != 255
    out[has_label] = (1 - alpha) * photo[has_label] + alpha * pic[has_label]
    return out
