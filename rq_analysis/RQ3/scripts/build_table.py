import csv
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("BLIA", "AdaptiveBL", "FLIM", "KEPT", "CoSIL")
VARIANTS = ("Raw", "No-Mention", "Remove-D", "Remove-L", "Remove-S",
            "Remove-R", "Remove-N", "Remove-DL", "Remove-DLS", "Remove-RN")
METRICS = ("Top-1", "Top-3", "Top-5", "Top-10", "MAP", "MRR")


def render_cell(row, reference, metric, baseline):
    raw = Decimal(reference["raw_table_score"])
    if (row["n_pairs"] != reference["n_pairs"]
            or Decimal(row["raw_table_score"]) != raw
            or row["score_aggregation"] != "report_micro"):
        raise ValueError("Inconsistent baseline or cohort")
    score = raw if baseline else Decimal(row["ablated_table_score"])
    cell = f"{score * 100:.2f}" if metric.startswith("Top-") else f"{score:.4f}"
    if baseline:
        return cell
    change = round(100 * (score - raw) / raw, 2) if raw else None
    percent = "--" if change is None else (f"{change:+.2f}%" if change else "0.00%")
    star = "*" if row["p_raw"] and Decimal(row["p_raw"]) < Decimal("0.05") else ""
    return f"{cell} ({percent}){star}"


def main():
    tests = {}
    with (ROOT / "results/ablation_tests.csv").open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            key = row["method"], row["ablation"], row["metric"]
            if key in tests:
                raise ValueError(f"Duplicate result for {key}")
            tests[key] = row
    rows = []
    for method in METHODS:
        for variant in VARIANTS:
            cells = []
            for metric in METRICS:
                reference = tests[method, "No-Mention", metric]
                baseline = variant == "Raw"
                row = reference if baseline else tests[method, variant, metric]
                cells.append(render_cell(row, reference, metric, baseline))
            rows.append([method, variant, *cells])
    target = ROOT / "tables/rq3-ablation.csv"
    target.parent.mkdir(exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["method", "variant", *(k.replace("Top-", "Top@") for k in METRICS)])
        writer.writerows(rows)
    print(target)


if __name__ == "__main__":
    main()
