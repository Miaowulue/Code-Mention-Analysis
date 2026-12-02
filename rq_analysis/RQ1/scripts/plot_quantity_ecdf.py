import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parents[1]
SERIES = {
    "ltr": ("LTR", "#181818", "o", "none", 3.5),
    "ablots": ("ABLoTS", "#454545", "s", "none", 4.2),
    "swe_bench_lite": ("SWE-bench Lite", "#222222", "^", "none", 4.6),
    "all": ("总体", "#777777", None, "none", 0),
}


def read_frequencies(path, positive_only):
    counts = defaultdict(Counter)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            population = "含提及报告" if positive_only else "全部报告"
            if row["统计层级"] in ("总体", "数据集") and row["范围"] == population:
                counts[row["数据集"], row["指标"]][int(row["值"])] += int(row["报告频数"])
    return counts


def main():
    parser = argparse.ArgumentParser(description='Plot the empirical distributions of report-level code mention quantities.')
    parser.add_argument("--input", type=Path, default=HERE / "results/02_ecdf.csv")
    parser.add_argument("--output", type=Path,
                        default=HERE / "figures/rq1-quantity-ecdf")
    parser.add_argument("--font", type=Path,
                        help="Use Chinese labels with this font file")
    population = parser.add_mutually_exclusive_group()
    population.add_argument("--positive-only", dest="positive_only", action="store_true", default=True)
    population.add_argument("--all-reports", dest="positive_only", action="store_false")
    args = parser.parse_args()

    counts = read_frequencies(args.input, args.positive_only)
    display_limits = {"M": 300 if args.positive_only else 200,
                      "U": 120 if args.positive_only else 100}
    chinese = FontProperties(fname=args.font, size=8.5)
    mpl.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.65})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.65), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.17, top=0.80, wspace=0.20)
    panels = {
        "M": ("(a) 代码提及次数分布", "代码提及次数"),
        "U": ("(b) 不同代码提及名称数分布", "不同代码提及名称数"),
    }
    if args.font is None:
        panels = {"M": ("(a) Mention occurrences", "Mention occurrences"),
                  "U": ("(b) Distinct mention names", "Distinct names")}
    handles = []
    for ax, (metric, (title, xlabel)) in zip(axes, panels.items()):
        end = display_limits[metric]
        start = 1 if args.positive_only else 0
        center = median(counts["all", metric].elements())
        ax.vlines(center, 0, 0.5, colors="#666666", linewidth=0.8,
                  linestyles=(0, (3, 2)), zorder=1.8)
        ax.axhline(0.5, color="#A0A0A0", linewidth=0.7, linestyle=(0, (3, 3)), zorder=1.5)
        ax.scatter(center, 0.5, s=20, color="#222222", edgecolors="white",
                   linewidths=0.45, zorder=5)
        grid = np.geomspace(start, end, 34) if args.positive_only else np.linspace(start, end, 28)
        thresholds = np.unique(np.rint(grid).astype(int))
        for dataset, (label, color, marker, facecolor, size) in SERIES.items():
            if dataset == "all" and args.font is None:
                label = "Overall"
            frequencies = counts[dataset, metric]
            label = f"{label} (n={frequencies.total()})"
            values = sorted(frequencies)
            cumulative = np.cumsum([frequencies[value] for value in values]) / frequencies.total()
            if marker is None:
                visible = np.flatnonzero(np.asarray(values) <= end)
                x = [start, *(values[i] for i in visible), end]
                y = [0, *cumulative[visible], cumulative[visible[-1]] if len(visible) else 0]
                artist, = ax.step(x, y, where="post", label=label, color=color,
                                  linewidth=1.1, zorder=2)
            else:
                indices = np.searchsorted(values, thresholds, side="right")
                proportions = np.concatenate(([0], cumulative))[indices]
                artist, = ax.plot(thresholds, proportions, linestyle="none", label=label,
                                  marker=marker, markersize=size, markerfacecolor=facecolor,
                                  markeredgecolor=color, markeredgewidth=0.75, zorder=3)
            if metric == "M":
                handles.append(artist)
        if args.positive_only:
            ax.set_xscale("log")
            ax.set_xlim(start / 1.08, end * 1.08)
            ticks = [1, 2, 5, 10, 20, 50]
            if metric == "M":
                ticks.append(100)
            ticks.append(end)
            ax.tick_params(axis="x", which="minor", length=0)
        else:
            ax.set_xlim(-0.018 * end, end)
            ticks = list(np.linspace(0, end, 5).astype(int))
        ticks = sorted({*ticks, center})
        ax.set_xticks(ticks, labels=[f"{value:g}" for value in ticks])
        ax.set_ylim(-0.015, 1.035)
        ax.set_yticks(np.linspace(0, 1, 5))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_title(title, fontproperties=chinese, pad=7)
        if args.positive_only:
            xlabel += "（对数刻度）" if args.font else " (log scale)"
        ax.set_xlabel(xlabel, fontproperties=chinese, labelpad=6)
        ax.set_axisbelow(True)
        for level in (0.25, 0.75, 1):
            ax.axhline(level, color="#E6E6E6", linewidth=0.45, zorder=1)
        ax.spines[["left", "bottom"]].set_color("#777777")
        ax.tick_params(length=2.5, width=0.6, pad=2.5)
        ax.tick_params(axis="y", labelleft=True)
    axes[0].set_ylabel("累计报告比例" if args.font else "Cumulative proportion", fontproperties=chinese, labelpad=6)
    handles.append(Line2D([], [], color="#666666", linewidth=0.8,
                          linestyle=(0, (3, 2)), label="总体中位数" if args.font else "Overall median"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.984),
               ncol=5, frameon=False, prop=chinese, handlelength=1.7, columnspacing=1.0)

    fig.canvas.draw()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix(".pdf"))
    fig.savefig(args.output.with_suffix(".svg"))
    fig.savefig(args.output.with_suffix(".png"), dpi=600)


if __name__ == "__main__":
    main()
