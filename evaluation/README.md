# Evaluation

All evaluation scripts take the judged outputs JSON produced by `judge/judge_postprocess.py` and write results to Excel files.

```bash
pip install pandas openpyxl
```

---

## evaluate_overall.py

Computes dataset-level statistics across all models.

**Output sheets:**

| Sheet | Contents |
|---|---|
| `ByType_AllCorrect` | % of questions all models answered correctly, by question type |
| `Overall_AllCorrect` | Overall % correct by all models |
| `Type_Distribution` | Count and % of each question type |
| `ByDisaster_AllCorrect` | % correct by all models, broken down by disaster category |
| `ByType_MostCorrect` | % correct by ≥ N−2 models, by question type |
| `Overall_MostCorrect` | Overall % correct by ≥ N−2 models |
| `ByDisaster_MostCorrect` | % correct by ≥ N−2 models, by disaster category |

```bash
python evaluation/evaluate_overall.py \
    --input  outputs/all_models_judged.json \
    --output results/evaluation_overall.xlsx
```

---

## evaluate_by_question_type.py

Computes per-model metrics broken down by question type.

**Metrics:**

| Question type | Metric |
|---|---|
| Yes/No | Accuracy |
| Open-Ended | Accuracy |
| Multiple-Choice | Micro Precision, Recall, F1 |

```bash
python evaluation/evaluate_by_question_type.py \
    --input  outputs/all_models_judged.json \
    --output results/metrics_by_question_type.xlsx
```

---

## evaluate_by_region.py

Computes per-model metrics broken down by geographic region. Region is inferred from the image path using keyword matching (e.g., `harvey` → North America South-Central).

**Output:** One Excel sheet per model (`Regions_<model_name>`).

```bash
python evaluation/evaluate_by_region.py \
    --input  outputs/all_models_judged.json \
    --output results/metrics_by_region.xlsx
```
