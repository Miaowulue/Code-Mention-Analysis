import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
DATASETS = (("ltr", "LTR"), ("ablots", "ABLoTS"), ("swe_bench_lite", "SWE-bench Lite"))
STAGES = ("D", "D + L", "D + L + S")


def summarize(path):
    counts = defaultdict(Counter)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            counts[row["dataset"]] = Counter({k: int(row[k]) for k in ("D", "L", "S", "none")})
    return counts


def main():
    parser = argparse.ArgumentParser(description='Plot cumulative report coverage from file-level relations.')
    parser.add_argument("--input", type=Path,
                        default=ROOT / "results/cumulative_report_coverage.csv")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "figures/rq2-cumulative-relations")
    parser.add_argument("--font", type=Path,
                        help="Use Chinese labels with this font file")
    args = parser.parse_args()

    counts = summarize(args.input)
    counts["all"] = sum((counts[dataset] for dataset, _ in DATASETS), Counter())
    series = (*DATASETS, ("all", "总体" if args.font else "Overall"))
    mpl.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.34})
    font = FontProperties(fname=args.font, size=8)
    fig, ax = plt.subplots(figsize=(6.6, 2.45))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.205, top=0.81)
    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.54, 2.54)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xticks(range(len(STAGES)), labels=STAGES)
    ax.set_ylabel("累计报告覆盖率" if args.font else "Cumulative report coverage", fontproperties=font, labelpad=5)
    ax.set_axisbelow(True)
    ax.spines[["left", "bottom"]].set_color("#707070")
    ax.tick_params(axis="both", width=0.5, length=2.5, pad=2)

    hatches = ("", "--", "|", "//")
    vertical_bars = []
    for offset, (dataset, label), hatch in zip((-0.345, -0.115, 0.115, 0.345), series, hatches):
        report_counts = counts[dataset]
        denominator = report_counts.total()
        if not denominator:
            raise ValueError(f"No reports for {dataset}")
        cumulative = [sum(report_counts[k] for k in group) for group in ("D", "DL", "DLS")]
        proportions = [n / denominator for n in cumulative]
        bars = ax.bar([i + offset for i in range(len(STAGES))], proportions, width=0.155,
                      label=label, color="white", hatch=hatch, edgecolor="#424242", linewidth=0.62)
        if hatch == "|":
            vertical_bars.extend(bars)
        ax.bar_label(bars, labels=[f"{proportion:.2%}" for proportion in proportions], padding=2.7, fontsize=7)
        print(f"{label} (n={denominator:,}): {dict(zip(STAGES, cumulative))}")

    fig.legend(loc="upper center", bbox_to_anchor=(0.54, 0.988), frameon=False,
               ncol=len(series), prop=font, handlelength=1.7, handleheight=1.65, columnspacing=1.8)

    # Center the vertical marks in each bar so they stay clear of both edges.
    for bar in vertical_bars:
        bar.set_hatch(None)
        positions = [bar.get_x() + fraction * bar.get_width() for fraction in (1 / 3, 2 / 3)]
        ax.vlines(positions, 0, bar.get_height(), colors="#424242", linewidth=0.34)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix(".pdf"), dpi=600)
    fig.savefig(args.output.with_suffix(".svg"))
    fig.savefig(args.output.with_suffix(".png"), dpi=600)


if __name__ == "__main__":
    main()
