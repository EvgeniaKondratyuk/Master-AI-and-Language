# %% Cell 1: Part 4 - per-page CER before and after the reading-order module: table and figure
from pathlib import Path
import csv
import json
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if ROOT.name == "src":
    ROOT = ROOT.parent
DATA = ROOT / "data" / "book564_exercise"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
FIG.mkdir(exist_ok=True)
all_pages = (DATA / "test_pages.txt").read_text().split()
debug_pages = (DATA / "debug_pages.txt").read_text().split()

base = json.loads((RESULTS / "part2_base_order.json").read_text())
rule = json.loads((RESULTS / "part3_rule.json").read_text())
flow = json.loads((RESULTS / "part3_flow.json").read_text())
rows = [{"page": p, "debug": p in debug_pages, "gt_chars": base[p]["gt_chars"],
         "cer_base": base[p]["cer"], "cer_rule": rule[p]["cer"], "cer_flow": flow[p]["cer"]}
        for p in all_pages]
with open(RESULTS / "part4_cer_per_page.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

rows.sort(key=lambda r: r["cer_base"])
y = list(range(len(rows)))
fig, ax = plt.subplots(figsize=(7, 10))
for i, r in enumerate(rows):
    ax.plot([r["cer_flow"], r["cer_base"]], [i, i], color="0.85", lw=1, zorder=1)
ax.scatter([r["cer_base"] for r in rows], y, color="0.55", s=18, label="base order (Part 2)", zorder=2)
ax.scatter([r["cer_flow"] for r in rows], y, color="tab:blue", s=18, label="reading order, flow (Part 3)", zorder=2)
ax.set_yticks(y)
ax.set_yticklabels([r["page"] + (" *" if r["debug"] else "") for r in rows], fontsize=7)
ax.set_xlim(0, 1)
ax.set_xlabel("page CER")
ax.set_title("Page CER before and after the reading-order module\n(* = debug page)")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "part4_cer_per_page.png", dpi=150)
print("saved", (FIG / "part4_cer_per_page.png").relative_to(ROOT))
# %%
