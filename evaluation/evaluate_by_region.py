"""
Per-model, per-geographic-region evaluation for the DisasterVQA benchmark.

Infers the geographic region from the image path using keyword matching,
then computes for each model and each region:
  - Yes/No accuracy
  - Open-Ended accuracy
  - Multiple-Choice micro precision, recall, and F1

Writes an Excel file with one sheet per model.

Usage:
    python evaluate_by_region.py \
        --input  outputs/judged/all_models_judged.json \
        --output results/metrics_by_region.xlsx
"""

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict

import pandas as pd

# Maps a keyword found in the image path to a geographic region.
REGION_MAP = {
    "california":       "North America (West Coast)",
    "srilanka":         "South Asia",
    "mexico":           "North America (South-west)",
    "iraq":             "Middle East",
    "harvey":           "North America (South-Central)",
    "irma":             "North America (South-east)",
    "maria":            "North America (Caribbean)",
    "nepal":            "South Asia",
    "chennai":          "South Asia",
    "yemen":            "Middle East",
    "chile":            "South America (West)",
    "greece":           "South Europe",
    "florence":         "North America (East Coast)",
    "michael":          "North America (South-Central)",
    "kerala":           "South Asia",
    "paris":            "West Europe",
    "jonas":            "North America (East Coast)",
    "syria":            "Middle East",
    "terremotoitalia":  "South Europe",
    "mangkhut":         "South-east Asia",
    "ukraine":          "East Europe",
    "hurricanesandy":   "North America (East Coast)",
    "accrafloods":      "West Africa",
    "hurricanemathew":  "North America (South-east)",
    "earthquakenepal":  "South Asia",
    "sandydamage":      "North America (East Coast)",
    "ecuador":          "South America (North-west)",
    "mathew":           "North America (South-east)",
    "ruby":             "South-east Asia",
}


def parse_args():
    p = argparse.ArgumentParser(description="Per-model, per-region DisasterVQA evaluation.")
    p.add_argument("-i", "--input", required=True, help="Judged outputs JSON.")
    p.add_argument("-o", "--output", default="metrics_by_region.xlsx", help="Output Excel file.")
    return p.parse_args()


def load_data(path):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as e:
        logging.error("Failed to load JSON: %s", e)
        sys.exit(1)


def discover_models(entry):
    reserved = {"id", "image_id", "image_path", "question", "question_type",
                "disaster_type", "groundtruth_answer", "choices", "dataset_source"}
    return [k for k in entry.keys() if k not in reserved]


def region_from_path(path):
    p = path.lower()
    for keyword, region in REGION_MAP.items():
        if keyword in p:
            return region
    return "Other"


def eval_yes_no(pred, gt):
    return int(isinstance(pred, str) and pred.strip().lower() == str(gt).strip().lower())


def eval_open(pred):
    return int(isinstance(pred, dict) and pred.get("decision", "").strip().lower() == "right")


def eval_mcq(pred, gt):
    p, g = set(pred or []), set(gt or [])
    tp = len(p & g)
    fp = len(p - g)
    fn = len(g - p)
    return tp, fp, fn


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    data = load_data(args.input)
    if not isinstance(data, list) or not data:
        logging.error("Input JSON must be a non-empty list.")
        sys.exit(1)

    models = discover_models(data[0])
    logging.info("Detected %d models: %s", len(models), models)

    region_total = Counter()
    region_model_metrics = {
        m: defaultdict(lambda: {
            "yes_total": 0, "yes_correct": 0,
            "open_total": 0, "open_correct": 0,
            "mcq_tp": 0, "mcq_fp": 0, "mcq_fn": 0,
        })
        for m in models
    }

    for rec in data:
        qtype = rec.get("question_type", "").strip().lower()
        gt = rec.get("groundtruth_answer")
        region = region_from_path(rec.get("image_path", ""))
        region_total[region] += 1

        for m in models:
            c = region_model_metrics[m][region]
            pred = rec.get(m)

            if qtype == "yes/no":
                c["yes_total"] += 1
                c["yes_correct"] += eval_yes_no(pred, gt)
            elif qtype.startswith("open"):
                c["open_total"] += 1
                c["open_correct"] += eval_open(pred)
            elif qtype.startswith("multiple"):
                tp, fp, fn = eval_mcq(pred, gt)
                c["mcq_tp"] += tp
                c["mcq_fp"] += fp
                c["mcq_fn"] += fn

    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        for m in models:
            rows = []
            for region, total in sorted(region_total.items()):
                d = region_model_metrics[m][region]
                row = {"region": region, "total_pairs": total}

                row["yesno_accuracy"] = (
                    d["yes_correct"] / d["yes_total"] if d["yes_total"] else None
                )
                row["open_accuracy"] = (
                    d["open_correct"] / d["open_total"] if d["open_total"] else None
                )

                tp, fp, fn = d["mcq_tp"], d["mcq_fp"], d["mcq_fn"]
                prec = tp / (tp + fp) if (tp + fp) else None
                rec = tp / (tp + fn) if (tp + fn) else None
                f1 = (2 * prec * rec / (prec + rec)
                      if (prec is not None and rec is not None and (prec + rec))
                      else None)

                row["mcq_precision"] = prec
                row["mcq_recall"] = rec
                row["mcq_f1"] = f1
                rows.append(row)

            pd.DataFrame(rows).to_excel(writer, sheet_name=f"Regions_{m}", index=False)

    logging.info("Saved region metrics to %s", args.output)


if __name__ == "__main__":
    main()
