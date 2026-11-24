"""Figure: errors of the complete model over the steps of free execution.

Left: maximum distance error max_v |d_hat - d| / beta; right: maximum flag
error max_v |s_hat - s|, both against the reference that follows the
model's selection, over the steps t of free execution on the ER and WS graphs
with 1024 vertices (up to the length of the shortest execution). Median (line) and 10-90 % quantiles (band) over seeds and graphs, for
the complete model on S_8 (margin 0.01, R_1 on, R_2 off) with and without P.

Usage: python analysis/fig_steps.py [OUT.tex]
"""
import statistics
import sys
from collections import defaultdict

from common import header, load_eval, load_runs, regularizers, unique

PATTERN = "*_e[23]_*"    # E2 (with P) and E3 (without P)
N, MARGIN = 8, 0.01
GRAPHS = ("er_1024", "ws_1024")
EVERY = 8                # plot every EVERY-th step
CLIP = (1e-8, 10)        # values outside are drawn at the axis limits
CONFIGS = [  # (R_1, R_2, P) -> label, color name, hex
    ((True, False, True), r"with $\mathcal{P}$", "stepsWith", "2E7EBC"),
    ((True, False, False), r"without $\mathcal{P}$", "stepsWithout", "C0392B"),
]
PANELS = [("err_max", r"$\varepsilon_d$", 1e-7, 3),
          ("s_err", r"$\varepsilon_s$", 1e-7, 3)]

runs = unique([r for r in load_runs(PATTERN)
        if r["config"]["data"].get("n") == N
        and r["config"]["train"]["margin"] == MARGIN
        and r["config"]["train"]["eta"] in (0, 1e-3)
        and regularizers(r["config"]) in {c[0] for c in CONFIGS}])

curves = defaultdict(list)  # (config, metric) -> list of per-step lists
for r in runs:
    key = regularizers(r["config"])
    for o in (o for g in GRAPHS for o in load_eval(r)["rollout"][g]):
        for metric, *_ in PANELS:
            curves[key, metric].append(o["per_step"][metric])


def stats(series):
    """(t, median, min, max) for t = 1, 1 + EVERY, ... and the last step."""
    length = min(map(len, series))
    ts = list(range(0, length, EVERY))
    if ts[-1] != length - 1:
        ts.append(length - 1)
    out = []
    for t in ts:
        v = [min(max(s[t], CLIP[0]), CLIP[1]) for s in series]  # log axis
        q = statistics.quantiles(v, n=10, method="inclusive")
        out.append((t + 1, statistics.median(v), q[0], q[-1]))
    return out


out = [header("fig_steps.py", PATTERN, runs)]
out += [rf"\definecolor{{{name}}}{{HTML}}{{{hexa}}}" for _, _, name, hexa in CONFIGS]
out.append(r"\begin{tikzpicture}")
for i, (metric, title, ymin, ymax) in enumerate(PANELS):
    pos = "" if i == 0 else r"at={(p0.south east)}, anchor=south west, xshift=1.4cm,"
    out.append(rf"""\begin{{axis}}[
  name=p{i}, {pos}
  width=0.38\linewidth, height=4.5cm, scale only axis,
  ymode=log, xmin=0, xmax=1030, ymin={ymin:g}, ymax={ymax:g},
  xtick={{1,256,512,768,1024}}, xticklabel style={{/pgf/number format/1000 sep={{}}}},
  ytick={{1e-6,1e-4,1e-2,1}},
  title={{{title}}}, title style={{font=\small}},
  xlabel={{Step $t$}},
  axis x line*=bottom, axis y line*=left, tick align=outside,
  tick label style={{font=\small}}, label style={{font=\small}},
  legend style={{draw=none, font=\small, at={{(0.98,0.04)}}, anchor=south east, fill=none}},
  legend cell align=left,
]""")
    for key, label, color, _ in CONFIGS:
        s = stats(curves[key, metric])
        band = " ".join(f"({t},{lo:.4g})" for t, _, lo, _ in s)
        band += " " + " ".join(f"({t},{hi:.4g})" for t, _, _, hi in reversed(s))
        med = " ".join(f"({t},{m:.4g})" for t, m, _, _ in s)
        out += [rf"\addplot[draw=none, fill={color}, fill opacity=0.2, forget plot] coordinates {{{band}}} -- cycle;",
                rf"\addplot[{color}, thick] coordinates {{{med}}};"]
        if i == len(PANELS) - 1:
            out.append(rf"\addlegendentry{{{label}}}")
    out.append(r"\end{axis}")
out.append(r"\end{tikzpicture}")
tex = "\n".join(out) + "\n"

if len(sys.argv) > 1:
    with open(sys.argv[1], "w") as fh:
        fh.write(tex)
else:
    print(tex)
