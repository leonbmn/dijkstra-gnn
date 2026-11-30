"""Table: selection accuracy on ground-truth states without regularization.

For each size n of the training star (margin 0.01, lambda_1 = 0): number of
runs whose selector is correct in every state of every evaluation graph, mean
accuracy (over runs and evaluation sets, i.e. graph family x size), and worst
accuracy (minimum over runs and evaluation sets). Evaluation sets are the ER and
WS graphs with 64, 256, and 1024 vertices, as in the other tables. The regularized runs
(lambda_1 > 0) are summarized in a comment for the caption.

Usage: python analysis/table_accuracy.py [OUT.tex]
"""
import statistics
import sys
from collections import defaultdict

from common import header, load_eval, load_runs

PATTERN = "*_e1*_selector_*"
MARGIN = 0.01

SIZES = (4, 8, 16, 32, 64)  # star sizes shown (as in fig_ratio.py)
FAMILIES = ("er", "ws")  # evaluation graphs (as in table_complete.py)
EVAL_SIZES = (64, 256, 1024)

runs = [r for r in load_runs(PATTERN) if r["config"]["train"]["margin"] == MARGIN
        and r["config"]["data"]["n"] in SIZES]
unreg, reg = defaultdict(list), defaultdict(list)
for r in runs:
    n = r["config"]["data"]["n"]
    sel = load_eval(r)["selection"]
    acc = [sel[f"{f}_{m}"] for f in FAMILIES for m in EVAL_SIZES]
    (reg if r["config"]["train"]["lam1"] > 0 else unreg)[n].append(acc)


def fmt(a):
    return "100" if a == 1 else f"{100 * a:.1f}"


rows = []
for n in sorted(unreg):
    a = unreg[n]
    correct = sum(min(x) == 1 for x in a)
    mean = statistics.mean(v for x in a for v in x)
    worst = min(v for x in a for v in x)
    rows.append(f"{n} & {correct}/{len(a)} & {fmt(mean)} & {fmt(worst)} \\\\")

reg_runs = [x for a in reg.values() for x in a]
reg_ok = sum(min(x) == 1 for x in reg_runs)

tex = "\n".join([
    header("table_accuracy.py", PATTERN, runs),
    f"% lambda_1 > 0: {reg_ok}/{len(reg_runs)} runs correct everywhere "
    f"(n = {', '.join(map(str, sorted(reg)))}; per n: {', '.join(str(len(reg[n])) for n in sorted(reg))} runs)",
    r"\begin{tabular}{r ccc}",
    r"\toprule",
    r"$n$ & correct runs & mean acc.\ (\%) & worst acc.\ (\%) \\",
    r"\midrule",
    *rows,
    r"\bottomrule",
    r"\end{tabular}",
]) + "\n"

if len(sys.argv) > 1:
    with open(sys.argv[1], "w") as fh:
        fh.write(tex)
else:
    print(tex)
