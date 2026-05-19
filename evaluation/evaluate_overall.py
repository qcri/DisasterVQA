"""
Overall and per-question-type evaluation for the DisasterVQA benchmark.

Reads judged model outputs and computes:
  1. Per-question-type accuracy (all models correct)
  2. Overall summary (all models correct)
  3. Question type distribution
  4. Per-disaster-type accuracy (all models correct)
  5. Per-question-type accuracy (most models correct: ≤2 wrong of N)
  6. Overall summary (most models correct)
  7. Per-disaster-type accuracy (most models correct)

Writes all tables to a single Excel workbook with one sheet per table.

Usage:
    python evaluate_overall.py \
        --input  outputs/judged/all_models_judged.json \
        --output results/evaluation_overall.xlsx
"""

import argparse
import json
import logging
import math
import sys
from collections import Counter

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Overall DisasterVQA evaluation.")
    p.add_argument("-i", "--input", required=True, help="Judged outputs JSON.")
    p.add_argument("-o", "--output", default="evaluation_overall.xlsx", help="Output Excel file.")
    return p.parse_args()


def load_data(path):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as e:
        logging.error("Could not load JSON: %s", e)
        sys.exit(1)


def discover_models(entry):
    reserved = {"id", "image_id", "image_path", "question", "question_type",
                "disaster_type", "groundtruth_answer", "choices"}
    return [k for k in entry.keys() if k not in reserved]


def eval_yes_no(pred, gt):
    return isinstance(pred, str) and pred.strip().lower() == str(gt).strip().lower()


def eval_open_ended(pred):
    return isinstance(pred, dict) and pred.get("decision", "").strip().lower() == "right"


def eval_mcq(pred, gt):
    return set(pred or []) == set(gt or [])


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    data = load_data(args.input)
    if not data or not isinstance(data, list):
        logging.error("Input must be a non-empty JSON list.")
        sys.exit(1)

    models = discover_models(data[0])
    n_models = len(models)
    logging.info("Found %d models: %s", n_models, models)

    type_stats = {}
    disaster_stats = {}
    overall_total = overall_allcorr = overall_mostcorr = 0

    for rec in data:
        qt = rec.get("question_type", "").strip()
        dt = rec.get("disaster_type", "").strip()
        overall_total += 1

        type_stats.setdefault(qt, {"total": 0, "all_correct": 0, "most_correct": 0})
        disaster_stats.setdefault(dt, {"total": 0, "all_correct": 0, "most_correct": 0})

        type_stats[qt]["total"] += 1
        disaster_stats[dt]["total"] += 1

        correct_flags = []
        for m in models:
            pred = rec.get(m)
            if qt.lower() == "yes/no":
                correct = eval_yes_no(pred, rec.get("groundtruth_answer"))
            elif qt.lower().startswith("multiple"):
                correct = eval_mcq(pred, rec.get("groundtruth_answer"))
            else:
                correct = eval_open_ended(pred)
            correct_flags.append(bool(correct))

        all_corr = all(correct_flags)
        most_corr = sum(correct_flags) >= (n_models - 2)

        if all_corr:
            type_stats[qt]["all_correct"] += 1
            disaster_stats[dt]["all_correct"] += 1
            overall_allcorr += 1
        if most_corr:
            type_stats[qt]["most_correct"] += 1
            disaster_stats[dt]["most_correct"] += 1
            overall_mostcorr += 1

    df_by_type = pd.DataFrame([
        {
            "question_type": qt,
            "total_questions": s["total"],
            "correct_by_all_models": s["all_correct"],
            "perc_correct_by_all_models": s["all_correct"] / s["total"] * 100,
        }
        for qt, s in type_stats.items()
    ]).sort_values("question_type")

    df_overall = pd.DataFrame([{
        "total_questions": overall_total,
        "questions_correct_by_all_models": overall_allcorr,
        "perc_correct_by_all_models_%": overall_allcorr / overall_total * 100,
    }])

    df_qdist = pd.DataFrame([
        {
            "question_type": qt,
            "count": s["total"],
            "pct_of_dataset": s["total"] / overall_total * 100,
        }
        for qt, s in type_stats.items()
    ]).sort_values("question_type")

    df_by_disaster = pd.DataFrame([
        {
            "disaster_type": dt,
            "total_questions": s["total"],
            "all_models_correct_count": s["all_correct"],
            "all_models_correct_pct": s["all_correct"] / s["total"] * 100,
        }
        for dt, s in disaster_stats.items()
    ]).sort_values("disaster_type")

    df_most_by_type = pd.DataFrame([
        {
            "question_type": qt,
            "total_questions": s["total"],
            "correct_by_most_models": s["most_correct"],
            "perc_correct_by_most_models": s["most_correct"] / s["total"] * 100,
        }
        for qt, s in type_stats.items()
    ]).sort_values("question_type")

    df_overall_most = pd.DataFrame([{
        "total_questions": overall_total,
        "questions_correct_by_most_models": overall_mostcorr,
        "perc_correct_by_most_models_%": overall_mostcorr / overall_total * 100,
    }])

    df_most_by_disaster = pd.DataFrame([
        {
            "disaster_type": dt,
            "total_questions": s["total"],
            "correct_by_most_models": s["most_correct"],
            "perc_correct_by_most_models": s["most_correct"] / s["total"] * 100,
        }
        for dt, s in disaster_stats.items()
    ]).sort_values("disaster_type")

    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        df_by_type.to_excel(writer, sheet_name="ByType_AllCorrect", index=False)
        df_overall.to_excel(writer, sheet_name="Overall_AllCorrect", index=False)
        df_qdist.to_excel(writer, sheet_name="Type_Distribution", index=False)
        df_by_disaster.to_excel(writer, sheet_name="ByDisaster_AllCorrect", index=False)
        df_most_by_type.to_excel(writer, sheet_name="ByType_MostCorrect", index=False)
        df_overall_most.to_excel(writer, sheet_name="Overall_MostCorrect", index=False)
        df_most_by_disaster.to_excel(writer, sheet_name="ByDisaster_MostCorrect", index=False)

    logging.info("Saved evaluation summary to '%s'", args.output)


if __name__ == "__main__":
    main()
