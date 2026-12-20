# %%
from pathlib import Path
import random
import shutil

ROOT = Path.cwd()
if ROOT.name == "src": 
    ROOT = ROOT.parent

TRAIN = ROOT / "data" / "bentham_train"
OUT = ROOT / "data" / "to_annotate"
OUT.mkdir(exist_ok=True)

pages = sorted(TRAIN.glob("*.jpg"))
print(len(pages), "pages in bentham_train")

random.seed(42)
chosen = sorted(random.sample(pages, 20))

for p in chosen:
    shutil.copy(p, OUT / p.name)

(ROOT / "annotations" / "selected_pages.txt").write_text(
    "\n".join(p.name for p in chosen) + "\n")
print("copied", len(chosen), "pages to data/to_annotate/")


