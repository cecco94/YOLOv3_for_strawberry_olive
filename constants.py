import torch


# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Anchor boxes for each feature map scaled between 0 and 1
# 3 feature maps at 3 different scales based on YOLOv3 paper
ANCHORS = [
    [(0.28, 0.22), (0.38, 0.48), (0.9, 0.78)],
    [(0.07, 0.15), (0.15, 0.11), (0.14, 0.29)],
    [(0.02, 0.03), (0.04, 0.07), (0.08, 0.06)],
]

BATCH_SIZE = 20

leanring_rate = 1e-5

EPOCHS = 100
PATIENCE = 10

image_size = 416

# Grid cell sizes
s = [image_size // 32, image_size // 16, image_size // 8]

class_labels = ["fragola", "oliva"]