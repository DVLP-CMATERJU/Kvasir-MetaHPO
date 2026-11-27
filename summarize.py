#!/usr/bin/env python3
"""Collects runs/*/result.json into results_summary.csv and prints a
LaTeX-ready table (test-set mean ± std over seeds)."""
import csv, glob, json, os, sys
RUNS = sys.argv[1] if len(sys.argv) > 1 else "runs"      # e.g. python summarize.py runs_logspace
rows = []
for f in sorted(glob.glob(os.path.join(os.path.dirname(__file__) or ".", RUNS, "*", "result.json"))):
    r = json.load(open(f)); s = r["summary_mean_std"]
    rows.append(dict(method=r["method"], encoder="ImageNet" if r["pretrained"] else "scratch",
                     protocol=r["protocol"], evals=r["n_evals"],
                     search_h=round(r["search_time_s"] / 3600, 2), total_h=round(r["total_time_s"] / 3600, 2),
                     **{k: f"{v[0]:.4f}±{v[1]:.4f}" for k, v in s.items()},
                     **{f"best_{k}": f"{v:.4g}" for k, v in r["best_params"].items()}))
if not rows:
    raise SystemExit("no runs/*/result.json yet")
order = {"baseline": 0, "grid": 1, "random": 2, "hho": 3, "woa": 4}
rows.sort(key=lambda r: (r["encoder"] != "ImageNet", order[r["method"]]))
OUTCSV = f"results_summary_{RUNS}.csv" if RUNS != "runs" else "results_summary.csv"
with open(OUTCSV, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
name = {"baseline": "Baseline (manual)", "grid": "Grid search", "random": "Random search", "hho": "HHO", "woa": "WOA"}
print("% per-image test metrics, mean $\\pm$ std over seeds")
print("Encoder & Method & Precision & Recall & Dice & IoU & Evals & Time (h) \\\\ \\hline")
for r in rows:
    f = lambda k: r[k].replace("±", " $\\pm$ ")
    print(f"{r['encoder']} & {name[r['method']]} & {f('img_precision')} & {f('img_recall')} & "
          f"{f('img_dice')} & {f('img_iou')} & {r['evals']} & {r['total_h']} \\\\")
print(f"\nwrote {OUTCSV}")
