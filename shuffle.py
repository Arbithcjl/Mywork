import numpy as np

path = "datasets/splits/train.npz"
data = np.load(path)

save_dict = {k: data[k] for k in data.files}

y = save_dict["y"].copy()
np.random.seed(2026)
np.random.shuffle(y)

save_dict["y"] = y

np.savez("datasets/splits/train_shuffle_y.npz", **save_dict)
print("Saved shuffled-label train set.")