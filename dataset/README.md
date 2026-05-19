# Dataset

## disasterVQA_dataset.json

The benchmark dataset contains **4,405 QA pairs** across **1,395 unique disaster images**.

### Entry schema

```json
{
  "id": "unique entry identifier",
  "image_id": "source image identifier",
  "image_path": "relative path to the image file",
  "dataset_source": "MEDIC | CrisisMMD | Incidents1M",
  "disaster_type": "earthquake | flood | hurricane | fire | accidents | storm | wildfire | landslide | other",
  "question_type": "Yes/No | Multiple-Choice | Open-Ended",
  "question": "the question text",
  "groundtruth_answer": "Yes/No string | list of correct choice letters | list of valid answer phrases",
  "choices": {"A": "...", "B": "...", "C": "...", "D": "..."}
}
```

`choices` is only present for Multiple-Choice entries.  
`groundtruth_answer` is a list of synonyms for Open-Ended entries.

### Statistics

| Question type | Count | % |
|---|---|---|
| Yes/No | 2,153 | 48.9% |
| Multiple-Choice | 1,693 | 38.4% |
| Open-Ended | 559 | 12.7% |

| Source dataset | Images | QA pairs |
|---|---|---|
| MEDIC | 400 | 1,685 |
| Incidents1M | 150 | 1,423 |
| CrisisMMD | 318 | 1,297 |

## disasterVQA_allmodel_judge_outputs.json

Pre-computed, judge-processed outputs from all eight models evaluated in the paper. This file is the direct input to the evaluation scripts in `evaluation/` and lets you reproduce the paper's results without re-running inference or the judge.

### Entry schema

Each entry corresponds to one QA pair and contains all metadata fields from `disasterVQA_dataset.json` plus one key per model holding that model's judged answer:

```json
{
  "id": "...",
  "image_id": "...",
  "image_path": "...",
  "question_type": "Yes/No | Multiple-Choice | Open-Ended",
  "question": "...",
  "groundtruth_answer": "...",
  "choices": {},
  "gpt-4o":       "Yes",
  "gpt-4o-mini":  "No",
  "llama3.2-11b": ["A"],
  "mistral-small": {"decision": "Right", "answer": "flooding"},
  ...
}
```

Judged answer types by question type:

| Question type | Type | Example |
|---|---|---|
| Yes/No | string | `"Yes"` |
| Multiple-Choice | list of letters | `["A", "C"]` |
| Open-Ended | dict with decision + answer phrase | `{"decision": "Right", "answer": "fire"}` |

## Images

The images are **not** included in this repository due to their size (868 files, ~350 MB). Download them from the original sources:

- **MEDIC**: https://crisisnlp.qcri.org/medic
- **CrisisMMD**: https://crisisnlp.qcri.org/crisismmd
- **Incidents1M**: https://incidents1m.csail.mit.edu

After downloading, update the `image_path` values in `disasterVQA_dataset.json` to point to your local copies, or place them in a `DisasterVQA/` folder that mirrors the paths already recorded in the JSON.
