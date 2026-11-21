"""Figure: ratio R_1 h^2 / (gamma - eps) of condition (i) in thm:main.

Median and range over seeds, per size n of the training star and lambda_1
(margin 0.01). eps is the final hinge loss on S_n, h = beta / (n - 3).

Usage: python analysis/fig_ratio.py [OUT.tex]
"""
import statistics
import sys
from collections import defaultdict

from common import header, load_runs

PATTERN = "*_e1*_selector_*"
MARGIN = 0.01
SIZES = (4, 8, 16, 32, 64)  # star sizes shown (powers of two only)
LAMS = [0, 1e-4, 1e-3, 1e-2, 1e-1, 1]
COLORS = {0: ("ratioZero", "C0392B"), 1e-4: ("ratioA", "94C4DF"),
          1e-3: ("ratioB", "5BA3D0"), 1e-2: ("ratioC", "2E7EBC"),
          1e-1: ("ratioD", "0D57A1"), 1: ("ratioE", "08306B")}
NAMES = {0: "0", 1e-4: "10^{-4}", 1e-3: "10^{-3}", 1e-2: "10^{-2}",
         1e-1: "10^{-1}", 1: "1"}

runs = [r for r in load_runs(PATTERN)
        if r["config"]["train"]["margin"] == MARGIN and r["config"]["data"]["n"] in SIZES]
ratios = defaultdict(list)
for r in runs:
    c, cert = r["config"], r["evaluation"]["certificate"]
    n, lam = c["data"]["n"], c["train"]["lam1"]
    h = c["data"]["beta"] / (n - 3)
    ratios[lam, n].append(cert["r1"] * h**2 / (MARGIN - cert["eps"]))

sizes = sorted({n for _, n in ratios})
out = [header("fig_ratio.py", PATTERN, runs)]
out += [rf"\definecolor{{{c}}}{{HTML}}{{{x}}}" for c, x in COLORS.values()]
out.append(r"""\begin{tikzpicture}
\begin{axis}[
  width=0.5\linewidth, height=7.5cm,
  xmode=log, log basis x=2, ymode=log,
  xmin=3.6, xmax=72, ymin=4e-5, ymax=5e3,
  xtick={%s}, xticklabels={%s},
  ytick={1e-4,1e-2,1,1e2},
  xlabel={Size $n$ of the training star $S_n$},
  ylabel={$\cR_1 h^2 / (\gamma - \varepsilon)$},
  axis x line*=bottom, axis y line*=left, tick align=outside,
  tick label style={font=\small}, label style={font=\small},
  legend style={draw=none, font=\small, at={(1.03,0.5)}, anchor=west, cells={anchor=west}},
  legend cell align=left,
  clip=true,
]
%% region where condition (i) fails
\addplot[draw=none, fill=black!7, forget plot] coordinates {(3.6,1) (72,1) (72,5e3) (3.6,5e3)} -- cycle;
\addplot[black!60, dashed, forget plot] coordinates {(3.6,1) (72,1)};
\node[anchor=south west, font=\scriptsize, text=black!60] at (axis cs:3.8,1.3) {No guarantee};
\addlegendimage{empty legend}\addlegendentry{\hspace{-0.6cm}$\lambda_1$}""" % (
    ",".join(map(str, sizes)), ",".join(map(str, sizes))))
for lam in LAMS:
    stats = [(n, statistics.median(ratios[lam, n]), min(ratios[lam, n]), max(ratios[lam, n]))
             for n in sizes if (lam, n) in ratios]
    band = " ".join(f"({n},{lo:.4g})" for n, _, lo, _ in stats)
    band += " " + " ".join(f"({n},{hi:.4g})" for n, _, _, hi in reversed(stats))
    med = " ".join(f"({n},{m:.4g})" for n, m, _, _ in stats)
    col = COLORS[lam][0]
    out += [f"% lambda_1 = {NAMES[lam]}",
            rf"\addplot[draw=none, fill={col}, fill opacity=0.25, forget plot] coordinates {{{band}}} -- cycle;",
            rf"\addplot[{col}, thick, mark=*, mark size=1.4pt] coordinates {{{med}}};",
            rf"\addlegendentry{{${NAMES[lam]}$}}"]
out.append("\\end{axis}\n\\end{tikzpicture}")
tex = "\n".join(out) + "\n"

if len(sys.argv) > 1:
    with open(sys.argv[1], "w") as fh:
        fh.write(tex)
else:
    print(tex)
