"""Table: our complete model and the standard MPNN, trained on S_8 or on ER graphs.

Rows: our model (R_1 and P, lambda_2 = 0, margin 0.01) and the standard MPNN
(same message-passing layer, all vertices active, P), each trained on the star
S_8 or on the training set of 1000 Erdos-Renyi graphs. Cells: mean +- standard
deviation over seeds of the per-seed mean over the ER and WS evaluation graphs
of each size, for the correct steps and the prefix (%). Best mean per column
in bold; rows without runs show dashes.

Usage: python analysis/table_compare.py [OUT.tex] [--sizes 64,256,1024]
           [--metrics steps,prefix]
"""
import argparse
import statistics
from collections import defaultdict

from common import header, load_eval, load_runs, unique

FAMILIES = ("er", "ws")
TITLES = {"steps": "Step accuracy (\\%)", "prefix": "Prefix (\\%)"}
KEYS = {"steps": "correct_steps", "prefix": "prefix"}


def ours(c):
    t = c["train"]
    return (c["model"]["_target_"].endswith("DijkstraMPNN") and t["margin"] == 0.01
            and t["lam1"] == 1 and t["lam2"] == 0 and t["eta"] == 1e-3)


def plain(c):
    return c["model"]["_target_"].endswith("PlainMPNN") and c["train"]["eta"] == 1e-3


ROWS = [  # label, training data, sweep pattern, filter
    ("Ours", "$S_8$", "*_e2_full_*", lambda c: ours(c) and c["data"].get("n") == 8),
    ("Ours", "ER", "*_e6_*", ours),
    ("Standard MPNN", "$S_8$", "*_e4_plain_star_*", plain),
    ("Standard MPNN", "ER", "*_e4_plain_er_*", plain),
]

p = argparse.ArgumentParser()
p.add_argument("out", nargs="?")
p.add_argument("--sizes", default="64,256,1024")
p.add_argument("--metrics", default="steps,prefix")
args = p.parse_args()
sizes = [int(s) for s in args.sizes.split(",")]
metrics = args.metrics.split(",")
cols = [(m, n) for m in metrics for n in sizes]

values, used = defaultdict(list), []
for i, (_, _, pattern, keep) in enumerate(ROWS):
    runs = unique([r for r in load_runs(pattern) if keep(r["config"])])
    used += runs
    for r in runs:
        ev = load_eval(r)["rollout"]
        for m, n in cols:
            ex = [o for f in FAMILIES for o in ev[f"{f}_{n}"]]
            values[i, m, n].append(100 * statistics.mean(o[KEYS[m]] for o in ex))

best = {c: max((statistics.mean(values[(i, *c)]) for i in range(len(ROWS)) if values[(i, *c)]),
               default=None) for c in cols}


def cell(i, m, n):
    v = values[i, m, n]
    if not v:
        return "--"
    mean, sd = statistics.mean(v), statistics.pstdev(v)
    shown = ("100" if mean == 100 else "{>}99.9" if mean > 99.9
             else "0" if mean == 0 else "{<}0.1" if mean < 0.1 else f"{mean:.1f}")
    value = f"\\bm{{{shown}}}" if abs(mean - best[m, n]) < 0.05 else shown
    return f"${value}$\\,{{\\scriptsize$\\pm {sd:.1f}$}}"  # small deviation


w = len(sizes)
lines = []
for i, (label, data, _, _) in enumerate(ROWS):
    seeds = len(values[(i, *cols[0])])
    lines.append(" & ".join([f"{label} ({data})"] + [cell(i, m, n) for m, n in cols])
                 + r" \\" + f"  % {seeds} seeds")
    if i == 1:
        lines.append(r"\midrule")
groups = " & ".join(f"\\multicolumn{{{w}}}{{c}}{{{TITLES[m]}}}" for m in metrics)
rules = " ".join(f"\\cmidrule(lr){{{2 + i * w}-{1 + (i + 1) * w}}}" for i in range(len(metrics)))
tex = "\n".join([
    header("table_compare.py", "*_e[246]_*", used),
    r"\setlength{\tabcolsep}{4.5pt}",  # local to the table float; keeps it within the text width
    r"\begin{tabular}{@{}l" + (" " + "c" * w) * len(metrics) + "@{}}",
    r"\toprule",
    f"Model & {groups} \\\\",
    rules,
    " & " + " & ".join(f"$n = {n}$" for _, n in cols) + r" \\",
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
