import ast
import random
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog, local_binary_pattern

APP = Path(__file__).resolve().parent / "app.py"
MODELS_DIR = APP.parent.parent / "models"
PER_CLASS = 40

if len(sys.argv) < 2:
    sys.exit("Usage: python check_flowers.py <path to the flowers folder>")
DATA_DIR = Path(sys.argv[1])

# ---- load the flower files, like load_models() in app.py
files = {
    "fl_logreg": "flowers_logreg.pkl",
    "fl_knn": "flowers_knn.pkl",
    "fl_voting": "flowers_voting.pkl",
    "fl_kmeans": "flowers_kmeans.pkl",
    "fl_mapping": "flowers_kmeans_mapping.pkl",
    "fl_scaler": "flowers_scaler.pkl",
    "fl_pca": "flowers_pca.pkl",
    "fl_classes": "flowers_classes.pkl",
}
M = {key: joblib.load(MODELS_DIR / name) for key, name in files.items()}
print("Classes in the saved model:", M["fl_classes"])
print("Scaler expects", M["fl_scaler"].n_features_in_, "features")

# ---- take the real flower functions out of app.py (without starting Streamlit)
tree = ast.parse(APP.read_text(encoding="utf-8"))
wanted = {"hist_norm", "hsv_hist", "extract_features", "predict_flower"}
ns = {"np": np, "cv2": cv2, "hog": hog,
      "local_binary_pattern": local_binary_pattern, "M": M}
for node in tree.body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "IMG_SIZE":
        ns["IMG_SIZE"] = ast.literal_eval(node.value)
    if isinstance(node, ast.FunctionDef) and node.name in wanted:
        exec(compile(ast.Module([node], []), str(APP), "exec"), ns)
print("IMG_SIZE in app.py:", ns["IMG_SIZE"])

n_feat = ns["extract_features"](np.zeros((ns["IMG_SIZE"], ns["IMG_SIZE"], 3), np.uint8)).shape[0]
print("app.py makes", n_feat, "features per image")
if n_feat != M["fl_scaler"].n_features_in_:
    sys.exit("MISMATCH: the app and the saved scaler use different features. "
             "Rerun the notebook and copy ALL flowers_*.pkl files again.")

# ---- predict real images with every model
random.seed(0)
model_names = ["Voting", "Logistic Regression", "KNN", "K-Means"]
right = {m: 0 for m in model_names}
total = 0
for cls in M["fl_classes"]:
    paths = [p for p in (DATA_DIR / cls).iterdir()
             if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    for p in random.sample(paths, min(PER_CLASS, len(paths))):
        img = Image.open(p)
        img.load()
        total += 1
        for m in model_names:
            label, _, _ = ns["predict_flower"](img, m)
            right[m] += int(label == cls)

print(f"\nTested {total} images")
for m in model_names:
    print(f"{m:22s} {right[m] / total:.3f}")
print("\nAbout 0.20 = guessing (something is mismatched). "
      "0.65 or more = the GUI pipeline works.")