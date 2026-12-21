# %%
from pathlib import Path
import random
import shutil

ROOT = Path.cwd()
if ROOT.name == "src":
    ROOT = ROOT.parent

IMAGES = ROOT / "data" / "bentham_train"
LABELS = ROOT / "data" / "cvat_export" / "batch-01" / "labels" / "train"

label_files = sorted(LABELS.glob("*.txt"))
pairs = []
for lab in label_files:
    img = IMAGES / f"{lab.stem}.jpg" # same name, different extension
    if img.exists():
        pairs.append((img, lab))
    else:
        print("no image for", lab.name)

print(len(label_files), "label files,", len(pairs), "with a matching image")