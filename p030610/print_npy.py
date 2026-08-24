import numpy as np

path = "/home/ser/Wav2vec2.0/contrastive_pair/final_all_labels.npy"

data = np.load(path, allow_pickle=True)

print(data)
print("type:", type(data))
print("shape:", getattr(data, "shape", None))
