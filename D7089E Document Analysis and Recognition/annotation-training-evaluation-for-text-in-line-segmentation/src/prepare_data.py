# %% Cell 1: pair each label file with its image, per batch
from pathlib import Path
import random
import shutil

ROOT = Path.cwd()
if ROOT.name == "src":
    ROOT = ROOT.parent
DATA = ROOT / "data"
IMAGES = DATA / "bentham_train"
BATCHES = ["batch-01", "batch-02"]

pairs_by_batch = {}
for batch in BATCHES:
    labels = sorted((DATA / "cvat_export" / batch / "labels" / "train").glob("*.txt"))
    pairs_by_batch[batch] = [(IMAGES / f"{lab.stem}.jpg", lab) for lab in labels]
    missing = [img.name for img, _ in pairs_by_batch[batch] if not img.exists()]
    print(batch, len(labels), "labels, missing images:", missing)

# %% Cell 2: split - 2 val pages from each batch, the rest train
random.seed(42)
train_pairs, val_pairs = [], []
for batch in BATCHES:
    pairs = pairs_by_batch[batch][:]
    random.shuffle(pairs)
    val_pairs += pairs[:2]
    train_pairs += pairs[2:]

print("train:", len(train_pairs), " val:", len(val_pairs))
print("val pages:", [img.stem for img, _ in val_pairs])

# %% Cell 3: build data/yolo_bentham in the layout YOLO expects
OUT = DATA / "yolo_bentham"
if OUT.exists():
    shutil.rmtree(OUT)

for split, pairs in [("train", train_pairs), ("val", val_pairs)]:
    (OUT / "images" / split).mkdir(parents=True)
    (OUT / "labels" / split).mkdir(parents=True)
    for img, lab in pairs:
        shutil.copy(img, OUT / "images" / split / img.name)
        shutil.copy(lab, OUT / "labels" / split / lab.name)

(OUT / "data.yaml").write_text(
    f"path: {OUT}\n"
    "train: images/train\n"
    "val: images/val\n"
    "names:\n"
    "  0: text-line\n"
    "  1: marginal_note\n"
    "  2: stamp\n")

print("train:", len(list((OUT / "images" / "train").glob("*.jpg"))),
      " val:", len(list((OUT / "images" / "val").glob("*.jpg"))))


# %% Cell 4: keep a copy of the labels and the split in the repo
ANNOT = ROOT / "annotations"
for batch in BATCHES:
    dst = ANNOT / batch
    dst.mkdir(parents=True, exist_ok=True)
    for _, lab in pairs_by_batch[batch]:
        shutil.copy(lab, dst / lab.name)
    print(batch, len(list(dst.glob("*.txt"))), "label files in", dst.relative_to(ROOT))

split_lines = ([f"train {img.stem}" for img, _ in train_pairs]
               + [f"val {img.stem}" for img, _ in val_pairs])
(ANNOT / "split.txt").write_text("\n".join(split_lines) + "\n")
print("split.txt:", len(split_lines), "lines")

# %% Cell 5: learning-curve subsets - the first n training pages, same 4 val pages
def build_subset(n):
    out = DATA / f"yolo_bentham_p{n:02d}"
    if out.exists():
        shutil.rmtree(out)
    for split, pairs in [("train", train_pairs[:n]), ("val", val_pairs)]:
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        for img, lab in pairs:
            shutil.copy(img, out / "images" / split / img.name)
            shutil.copy(lab, out / "labels" / split / lab.name)
    (out / "data.yaml").write_text((OUT / "data.yaml").read_text().replace(str(OUT), str(out)))
    print(out.name, "train:", [img.stem for img, _ in train_pairs[:n]])
    return out

build_subset(4)

