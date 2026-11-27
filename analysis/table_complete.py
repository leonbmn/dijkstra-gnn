"""Table: free execution of the complete model with and without regularization.

Complete models trained on S_n (margin 0.01). One row per combination of the
regularizers in --grid (each on or off; on means lambda = 1 or eta = 1e-3),
with lambda_2 fixed by --lam2 unless R_2 is part of the grid. For each graph
size in --sizes and each metric in --metrics, the cell shows mean +- standard
deviation over seeds of the per-seed mean over the ER and WS graphs:

  steps   correct steps in free execution (%)
  prefix  steps before the first error, relative to n (%)
  full    fully correct executions (%)
  flags   correct steps with exact flags as input (%; diag.json)

The best mean per column is set in bold. Rows without runs show dashes.

Usage: python analysis/table_complete.py [OUT.tex] [--n 8] [--lam2 0]
           [--grid R1,P] [--sizes 64,256,1024] [--metrics steps,prefix]
"""
import argparse
import statistics
from collections import defaultdict
from itertools import product

from common import header, load_diag, load_eval, load_runs, regularizers, unique

PATTERN = "*_e[235]*"  # E2 (all on), E3 (no P), E5/E5b (no R_1)
MARGIN = 0.01
FAMILIES = ("er", "ws")
NAMES = {"R1": r"$\cR_1$", "R2": r"$\cR_2$", "P": r"$\mathcal{P}$"}
INDEX = {"R1": 0, "R2": 1, "P": 2}  # position in regularizers(config)
TITLES = {"steps": "Step accuracy (\\%)", "prefix": "Prefix (\\%)",
          "full": "Fully correct (\\%)", "flags": "Exact flags (\\%)"}

p = argparse.ArgumentParser()
p.add_argument("out", nargs="?")
p.add_argument("--n", type=int, default=8)
p.add_argument("--lam2", type=float, default=0)
p.add_argument("--grid", default="R1,P")
p.add_argument("--sizes", default="64,256,1024")
p.add_argument("--metrics", default="steps,prefix")
args = p.parse_args()
grid = args.grid.split(",")
sizes = [int(s) for s in args.sizes.split(",")]
metrics = args.metrics.split(",")

runs = unique([
    r for r in load_runs(PATTERN)
    if r["config"]["model"]["_target_"].endswith("DijkstraMPNN")
    and r["config"]["data"].get("n") == args.n
    and r["config"]["train"]["margin"] == MARGIN
    and r["config"]["train"]["eta"] in (0, 1e-3)
    and r["config"]["train"]["lam1"] in (0, 1)
    and ("R2" in grid or r["config"]["train"]["lam2"] == args.lam2)
])


def per_seed(r):
    """{(metric, size): value} for one run, averaged over the graphs."""
    ev, diag = load_eval(r)["rollout"], None
    if "flags" in metrics:
        diag = load_diag(r)
    out = {}
    for n in sizes:
        ex = [o for f in FAMILIES for o in ev[f"{f}_{n}"]]
        out["steps", n] = statistics.mean(o["correct_steps"] for o in ex)
        out["prefix", n] = statistics.mean(o["prefix"] for o in ex)
        out["full", n] = statistics.mean(o["full"] for o in ex)
        if diag is not None:
            fl = [o for f in FAMILIES for o in diag["flags"][f"{f}_{n}"]]
            out["flags", n] = statistics.mean(o["correct_steps"] for o in fl)
    return out


values = defaultdict(list)  # (row key, metric, size) -> per-seed values
for r in runs:
    reg = regularizers(r["config"])
    key = tuple(reg[INDEX[g]] for g in grid)
    for (m, n), v in per_seed(r).items():
        values[key, m, n].append(100 * v)

rows = list(product((True, False), repeat=len(grid)))
cols = [(m, n) for m in metrics for n in sizes]
best = {c: max((statistics.mean(values[(k, *c)]) for k in rows if values[(k, *c)]), default=None)
        for c in cols}


def cell(key, m, n):
    v = values[key, m, n]
    if not v:
        return "--"
    mean, sd = statistics.mean(v), statistics.pstdev(v)
    # one decimal, but never round up to 100 or down to 0
    shown = ("100" if mean == 100 else "{>}99.9" if mean > 99.9
             else "0" if mean == 0 else "{<}0.1" if mean < 0.1 else f"{mean:.1f}")
    value = f"\\bm{{{shown}}}" if abs(mean - best[m, n]) < 0.05 else shown
    return f"${value}$\\,{{\\scriptsize$\\pm {sd:.1f}$}}"  # small deviation


mark = lambda on: r"\checkmark" if on else "--"
lines = []
for key in rows:
    seeds = len(values[key, cols[0][0], cols[0][1]])
    cells = [mark(x) for x in key] + [cell(key, m, n) for m, n in cols]
    lines.append(" & ".join(cells) + r" \\" + f"  % {seeds} seeds")

k, w = len(grid), len(sizes)
head = " & ".join(NAMES[g] for g in grid) + " & " + " & ".join(f"$n = {n}$" for _, n in cols) + r" \\"
groups = " & ".join(f"\\multicolumn{{{w}}}{{c}}{{{TITLES[m]}}}" for m in metrics)
rules = " ".join(f"\\cmidrule(lr){{{k + 1 + i * w}-{k + (i + 1) * w}}}" for i in range(len(metrics)))
tex = "\n".join([
    header("table_complete.py", PATTERN, runs),
    f"% S_{args.n}, margin {MARGIN}, grid {args.grid}"
    + ("" if "R2" in grid else f", lambda_2 = {args.lam2:g}"),
    r"\begin{tabular}{@{}" + "c" * k + (" " + "c" * w) * len(metrics) + "@{}}",
    r"\toprule",
    f"\\multicolumn{{{k}}}{{c}}{{Regularizer}} & {groups} \\\\",
    f"\\cmidrule(r){{1-{k}}} {rules}",
    head,
    r"\midrule",
    *lines,
    r"\bottomrule",
    r"\end{tabular}",
]) + "\n"

if args.out:
    with open(args.out, "w") as fh:
        fh.write(tex)
else:
    print(tex)
