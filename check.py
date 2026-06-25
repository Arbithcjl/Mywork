import numpy as np

train = np.load("datasets/splits/train.npz")
val = np.load("datasets/splits/val.npz")
test = np.load("datasets/splits/test.npz")

train_idx = set(train["original_indices"].tolist())
val_idx = set(val["original_indices"].tolist())
test_idx = set(test["original_indices"].tolist())

print("train:", len(train_idx))
print("val:", len(val_idx))
print("test:", len(test_idx))

print("train ∩ val :", len(train_idx & val_idx))
print("train ∩ test:", len(train_idx & test_idx))
print("val ∩ test  :", len(val_idx & test_idx))