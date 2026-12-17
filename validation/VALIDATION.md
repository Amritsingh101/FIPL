# `metrics.json` and the validation script

This document explains how to produce `submission/metrics.json` and how to check your submission before you send it.

## 1. `metrics.json`

Create the file by running `python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json`. Its format must match `submission_templates/metrics.example.json`:

```json
{
  "schema_version": "1.0",
  "candidate_name": "Your Name",
  "dataset": "practice_tickets.json",
  "n_tickets": 20,
  "metrics": {
    "solvability_accuracy": 0.85,
    "clarity_f1": 0.8333,
    "technical_routing_f1": 0.8571,
    "citation_hit_rate": 0.75,
    "avg_cost_usd_per_ticket": 0.0123
  }
}
```

Calculate the 5 metrics as follows, over **all** tickets in the file:

| Metric                    | Calculation                                                                                                                                                                                                                                                                      |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `solvability_accuracy`    | The number of tickets where your `solvable_by_ai.value` equals `gold.solvable_by_ai`, divided by the number of tickets.                                                                                                                                                          |
| `clarity_f1`              | F1 score where a "positive" is an **unclear** ticket. A gold positive means `gold.is_clear` is false. A predicted positive means your `clarity.is_clear` is false.                                                                                                               |
| `technical_routing_f1`    | F1 score where a "positive" is a ticket that **needs a developer**. A gold positive means `gold.requires_technical_team` is true. A predicted positive means your `requires_technical_team` is true.                                                                             |
| `citation_hit_rate`       | Consider only tickets whose gold `relevant_source_ids` list is non-empty. Count how many of those tickets have **at least one** of your citation IDs in the gold list, and divide by the number of such tickets. If there are none, the value is 0.                              |
| `avg_cost_usd_per_ticket` | The average of `telemetry.cost_usd` over all tickets. A local model has a cost of 0.                                                                                                                                                                                             |

**F1 definition**

- precision = TP ÷ (TP + FP)
- recall = TP ÷ (TP + FN)
- F1 = 2 × precision × recall ÷ (precision + recall) = 2·TP ÷ (2·TP + FP + FN)

TP is a ticket your system marked positive that is positive in the gold data. FP is a ticket your system marked positive that is negative in the gold data. FN is a ticket your system marked negative that is positive in the gold data.

**Special cases:** if your system predicts no positives and the gold data has no positives, F1 is 1.0. If your system predicts no positives but the gold data has some, F1 is 0.0.

**Rounding:** round every metric to **4 decimal places**.

## 2. Validation before submission

```bash
python validation/validate_submission.py --submission submission/
```

The script must print `OK`. If it prints `FAIL`, it lists the issues to correct. It checks the format only, not the quality of your solution.

You can also check your prediction file:

```bash
python validation/validate_submission.py --submission submission/ --predictions predictions.jsonl
```
