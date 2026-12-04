# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

`exam_result` records how a **closed** examination ended: `change` (the tax was changed) or `no change`. An empty value means the examination had not closed, so it is neither outcome and is left out (rule 4). Counts before training (notebook section 1):

| Tax year | change | no change | empty (not closed) |
|---|---|---|---|
| 2020 | 62 | 588 | 50 |
| 2021 | 77 | 573 | 50 |
| 2022 | 53 | 647 | 50 |
| 2023 | 95 | 905 | 60 |
| Total | 287 | 2,713 | 210 |

The majority class learned on the 2,000 closed 2020-2022 returns is `no change` (9.6% change). Always predicting it gives **0.905 accuracy on the 1,000 closed 2023 returns**: the accuracy every candidate must beat.

## What the model learns from

All kept features come from the filed Form 1040 or from records written before this year's return is filed, so they are known when a new return is scored (section 2):

| Feature | Source field | Reason | Timing |
|---|---|---|---|
| wages_amt | wages_amt | income level | Form 1040, at filing |
| wages_prior_year_amt | wages_prior_year_amt | earlier income | previous year's 1040, before filing |
| wage_change_amt | wages_amt - wages_prior_year_amt | sudden income drop | at filing |
| agi_amt | agi_amt | total income | at filing |
| deduction_amt | deduction_amt | size of the deduction | at filing |
| deduction_to_agi | deduction_amt / agi_amt | deduction large for the income | at filing |
| total_tax_amt | total_tax_amt | tax reported | at filing |
| withholding_amt | withholding_amt | tax withheld | at filing |
| withholding_missing | withholding_amt is empty | keeps empty different from 0 | at filing |
| prior_year_amended | prior_year_amended | earlier amended return | filing records, before filing |

Left out: return_id (identifier), filer_zip (where the filer lives, rule 2), synthetic_group (rule 3), posted_adjustment_amt (written when a case closes, so it leaks the result: 285 of 287 changes have a posted amount and no no-change return has one), tax_year (a period label), exam_result (the label).

Empty amounts: only `withholding_amt` has empties (157 in 2020-2022, 100 in 2023, 49 in 2024; 92 true zeros in 2020-2022). Each empty gets `withholding_missing = 1` and is filled with the 2020-2022 median (5,810). A true 0 keeps `withholding_missing = 0` and value 0, so the two stay different. The median is learned from 2020-2022 only.

## Two candidates, from the record

Both were trained on the 2,000 closed 2020-2022 returns and judged on the 1,000 closed 2023 returns, in experiment `/Users/<me>/week-04-challenge` (section 3; `outputs/runs.csv`). Each run recorded its parameters (model type, settings, years, rows, features, input versions, seed) and metrics for its final capacity flags.

| Run name | Run ID | Model | Accuracy at capacity | Baseline | ROC AUC | Avg precision |
|---|---|---|---|---|---|---|
| harbor_logistic_regression | ea2ff87a467f4c0fb75410813db9d6fb | scaled LogisticRegression, C=1, class_weight balanced | **0.911** | 0.905 | 0.812 | 0.424 |
| harbor_decision_tree | da3ef0ca5a1b4354a14f2abe78932ad9 | DecisionTree, max_depth 4, min_samples_leaf 25, balanced | 0.905 | 0.905 | 0.772 | 0.328 |

The logistic regression beats the baseline; the tree only equals it. The logistic regression also ranks changes better (higher AUC and average precision).

## Which error costs more for this group, and the list

**For Harbor, a missed change (false negative) costs more than a no-change examination (false positive).** The examiners' hours for 4 returns in 100 are spent whatever the list says, so a slot given to a no-change return uses about six hours that were already budgeted, while every changed return left unopened keeps the tax as filed and is counted as missed in the director's yearly report. So the list fills the whole capacity, and the candidate is the one that finds the most changes inside it (highest recall), with precision breaking a tie; it must also beat 0.905.

On the 2023 returns, at capacity (section 4):

| Candidate | TP | FP | FN | TN | Precision | Recall |
|---|---|---|---|---|---|---|
| logistic regression | 23 | 17 | 72 | 888 | 0.575 | 0.242 |
| decision tree | 20 | 20 | 75 | 885 | 0.500 | 0.211 |

Chosen: **logistic regression** (finds 3 more changes in the same 40 slots, with 3 fewer no-change examinations). Threshold: the capacity threshold, no stricter cutoff. Capacity: 40 of the 1,000 closed 2023 returns; 20 of the 500 2024 returns.

Tie rule: highest score first; returns sharing the score at the cut are taken in `return_id` order (ascending) until capacity is reached, so the list never holds more than capacity. The group may swap a tied return for another tied one by examiner judgement. Ties matter for the tree (31 returns share its 2023 cut score); for the chosen model there is one return at each cut.

The 2024 list: 20 returns, flagged `selected = 1` in `outputs/new_returns_list.csv` (all 500 returns, in score order).

### Checks from the submitted notebook

Produced by the section 4 cell (also `outputs/check_table.csv`):

| What | Years | Eligible rows | Batch | Capacity | Capacity-score cutoff | Above | Equal | Flagged |
|---|---|---|---|---|---|---|---|---|
| majority baseline: learn | 2020-2022 | 2,000 | | | | | | |
| majority baseline: measure (0.905) | 2023 | 1,000 | | | | | | |
| logistic regression | 2023 | 1,000 | 1,000 | 40 | 0.8954448528467127 | 39 | 1 | 40 |
| decision tree | 2023 | 1,000 | 1,000 | 40 | 0.9173431734317335 | 26 | 31 | 40 |
| logistic regression (chosen) | 2024 | 500 | 500 | 20 | 0.9033154020486123 | 19 | 1 | 20 |

### Checks from the submitted notebook

Insert your notebook's table here. Show the actual years and eligible row counts for learning
and evaluating the majority baseline. For both candidates on 2023 and the chosen candidate on
2024, show batch size, capacity-score cutoff, counts above and equal to that cutoff, and the
final flagged count. Name the notebook cell that produced these values.

## Why a return is on the list

Top return: **HN-2024-0241** (score 0.9996; section 5, `pushes` table, units log-odds).

This return is first mainly because its deduction (48,610) is about 2.8 times its adjusted gross income (17,130), which raised the score by about 8.2 log-odds; its wages also fell by 39,450 from the previous year (+1.05) and it reports no total tax (+0.70). Its low income itself pulled the score down a little (-0.81), and an examiner still decides whether to open the case: the score is a ranking signal, not a finding.

## Groups A and B

Chosen candidate's final flags on the 1,000 closed 2023 returns (section 5, `outputs/group_rates_2023.csv`):

| Group | Selected / eligible | Selection rate | Actual change rate |
|---|---|---|---|
| A | 28 / 663 | 4.22% | 9.80% (65) |
| B | 12 / 337 | 3.56% | 8.90% (30) |

Gap: **0.66 percentage points** (A higher). The list takes a slightly larger share of group A, in the same direction as A's slightly higher change rate, and the group is not a feature. The comparison does not say what causes the gap: it could come from features that differ between the groups, or from chance on 1,000 returns. It needs a reason and should be watched each year.

## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

**Prompting a language model, with an examiner checking every summary.** Harbor keeps no past summaries marked good or bad, so there is nothing to train on; building labels would take examiner time first. Prompting costs little to build and a small cost per case. A wrong summary could mislead the next reader of the case, so the model only drafts: the examiner who worked the case reads, corrects and signs it. Case data stay inside the approved environment (course data-handling rules); no taxpayer data goes to an unapproved service.

### Letters about paying over time, sent to one of three teams

**A trained classifier.** Harbor has 6,000 past letters, each marked with the team that answered it: good labels for a three-class model. Training is cheap and running it on about 40 letters a week costs almost nothing; it can be measured on held-out letters before use. A wrong team only delays the letter until that team passes it on, so the harm is a delay, not a wrong answer. The receiving team checks: a mail-room clerk reviews low-confidence letters, and teams return misrouted ones, which become new labels.

## Files and limits

Files: `outputs/runs.csv`, `outputs/holdout_predictions.csv`, `outputs/new_returns_list.csv`, plus `outputs/check_table.csv` and `outputs/group_rates_2023.csv`.

* Notebook source commit SHA: **TO FILL after commit** (not committed yet).
* Chosen MLflow run ID: ea2ff87a467f4c0fb75410813db9d6fb (harbor_logistic_regression); other run: da3ef0ca5a1b4354a14f2abe78932ad9.
* Inputs: `closed_returns` version 34, `new_returns` version 13 (read with `versionAsOf`), rows sorted by `return_id`.
* Python 3.12.3, scikit-learn 1.7.2, MLflow 3.12.0, SHAP 0.49.1, pandas 2.3.3, numpy 2.3.4; seed 42; tie rule: score descending, then `return_id` ascending.
* To regenerate: open `notebook` in the Git folder on the assigned serverless Python 3.12 environment, run all cells top to bottom (runtime check, `%pip install shap==0.49.1`, restart, setup, sections 1-6). The CSVs are written to `outputs/`. A replay makes new run IDs; match by run name.
* Not checked: the cause of the A/B gap; how the model behaves on later years; the exports come from an interactive run, not yet from a committed-source evidence run. Two extra runs from a first failed attempt of the section 3 cell also sit in the experiment; they are not in the exports.
