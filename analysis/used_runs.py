"""Run directories that enter the thesis tables and figures.

Applies the same filters as table_accuracy.py, table_complete.py (default
arguments), table_compare.py, and fig_steps.py and prints the union of the
selected run directories (relative to the repository root), one per line.
Used by slurm/reeval_100.sh to re-evaluate exactly these runs.

Usage: python analysis/used_runs.py [OUT.txt]
"""
import os
import sys

from common import load_runs, regularizers, unique

selected = {}  # run directory -> source


def add(runs, source):
    for r in runs:
        selected.setdefault(os.path.dirname(r["_path"]), source)


# table_accuracy.py: E1 selector, margin 0.01
# (only the star sizes in the table, i.e. not the supplements E1b/E1c)
add([r for r in load_runs("*_e1*_selector_*")
     if r["config"]["train"]["margin"] == 0.01
     and r["config"]["data"]["n"] in (4, 8, 16, 32, 64)], "accuracy")

# table_complete.py (defaults: n = 8, lambda_2 = 0, grid R1,P)
add(unique([
    r for r in load_runs("*_e[235]*")
    if r["config"]["model"]["_target_"].endswith("DijkstraMPNN")
    and r["config"]["data"].get("n") == 8
    and r["config"]["train"]["margin"] == 0.01
    and r["config"]["train"]["eta"] in (0, 1e-3)
    and r["config"]["train"]["lam1"] in (0, 1)
    and r["config"]["train"]["lam2"] == 0
]), "complete")


# table_compare.py
def ours(c):
    t = c["train"]
    return (c["model"]["_target_"].endswith("DijkstraMPNN") and t["margin"] == 0.01
            and t["lam1"] == 1 and t["lam2"] == 0 and t["eta"] == 1e-3)


def plain(c):
    return c["model"]["_target_"].endswith("PlainMPNN") and c["train"]["eta"] == 1e-3


for pattern, keep in [
    ("*_e2_full_*", lambda c: ours(c) and c["data"].get("n") == 8),
    ("*_e6_*", ours),
    ("*_e4_plain_star_*", plain),
    ("*_e4_plain_er_*", plain),
]:
    add(unique([r for r in load_runs(pattern) if keep(r["config"])]), "compare")

# fig_steps.py
add(unique([
    r for r in load_runs("*_e[23]_*")
    if r["config"]["data"].get("n") == 8
    and r["config"]["train"]["margin"] == 0.01
    and r["config"]["train"]["eta"] in (0, 1e-3)
    and regularizers(r["config"]) in {(True, False, True), (True, False, False)}
]), "steps")

lines = sorted(selected)
if len(sys.argv) > 1:
    with open(sys.argv[1], "w") as fh:
        fh.write("\n".join(lines) + "\n")
else:
    print("\n".join(lines))
counts = {}
for s in selected.values():
    counts[s] = counts.get(s, 0) + 1
print(f"{len(lines)} runs: {counts}", file=sys.stderr)
