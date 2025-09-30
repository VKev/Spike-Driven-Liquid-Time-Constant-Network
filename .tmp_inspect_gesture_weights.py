import numpy as np
from gesture import build_gesture_dataloaders
train_loader, valid_loader, test_loader, feat_dim, class_weights = build_gesture_dataloaders()
print("class_weights", class_weights)
print("sum", class_weights.sum())
