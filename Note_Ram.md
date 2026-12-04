# Note for Ram: the Harbor challenge in simple English

## The problem in one paragraph

Harbor is a made-up tax examination group. Each year more returns arrive than examiners can open: they can open only **4 out of every 100**. They want a computer model that learns from past results (2020-2023) and gives them an ordered list of this year's (2024) new returns, so the most likely "change" returns are opened first. We must also explain the list, check whether it treats made-up groups A and B differently, and give advice on two other tasks (writing cover-sheet summaries, and routing letters to one of three teams).

Data: `training.to6_challenge4_inputs.closed_returns` (3,210 past returns) and `new_returns` (500 returns for 2024).

## Step 1: Know the group's result (notebook section 1)

**What it means:** the label is `exam_result`: `change` (the examination changed the tax) or `no change`. Empty means the examination is not finished, so it is not a result.

**What I did:**
* Read both tables at fixed versions (closed v34, new v13) so the run can be repeated, and sorted rows by `return_id`.
* Counted the label per year: 287 change, 2,713 no change, 210 empty. I dropped the 210 empty rows.
* Split the data: learn from 2020-2022 (2,000 rows), test on 2023 (1,000 rows), list from 2024 (500 rows).
* The baseline: a "dumb model" that always says "no change" is right 90.5% of the time on 2023. Any real model must beat **0.905 accuracy**.

## Step 2: Choose what the model may learn from (section 2)

**What it means:** only use information known when the return is filed, never anything that identifies the person or where they live, and never the A/B group.

**What I did:**
* Kept: wages, prior-year wages, AGI, deduction, total tax, withholding, prior_year_amended.
* Added 3 simple helper features: wage change (this year minus last year), deduction divided by AGI, and a flag "withholding is missing".
* Left out: `return_id` (just an ID), `filer_zip` (where the person lives), `synthetic_group` (rule 3), `tax_year` (just a period label), and **`posted_adjustment_amt`**.
* Important catch: `posted_adjustment_amt` is written only when a case closes. 285 of the 287 "change" returns have it and no "no change" return has it. Using it would be cheating (it gives away the answer), and it does not exist when a new return is scored.
* Missing withholding: I filled empties with the 2020-2022 median (5,810) **and** set `withholding_missing = 1`. A real 0 keeps the flag at 0, so "missing" and "zero" stay different.

## Step 3: Train and record two candidates (section 3)

**What I did:**
* Candidate 1: logistic regression (with scaling). Candidate 2: decision tree (depth 4). Both use `class_weight="balanced"` because only about 10% of returns are "change".
* Each model is its own MLflow run in `/Users/<you>/week-04-challenge`, with parameters and metrics (tp, fp, fn, tn, precision, recall, accuracy, AUC).
* The given helper wrote `outputs/runs.csv` from the two run IDs.

**Result:** logistic regression accuracy 0.911 (beats 0.905); tree 0.905 (only equals it). Logistic regression also ranks better (AUC 0.812 vs 0.772).

Fix during the work: my first comparison query used `OR` in the MLflow filter, which MLflow does not support. I changed it to `run_id IN (...)`. That failed attempt left two extra runs in the experiment; they are not in the exports.

## Step 4: Set the group's list (section 4)

**Capacity rule:** 4 per 100. 2023 has 1,000 closed returns, so 40 slots; 2024 has 500, so 20 slots. We sort by score and take the top ones. If several returns share the score at the cut, we take them in `return_id` order so the list is never longer than capacity.

**Which error costs more (my choice):** a **missed change** (false negative) costs Harbor more. The examiners' hours are spent anyway, but a changed return nobody opens keeps the wrong tax and appears as "missed" in the director's report. So I fill all slots and pick the model that finds the most changes in them.

**2023 results at capacity:**

| Model | Found changes (TP) | Wasted exams (FP) | Missed (FN) | Correct no (TN) | Precision | Recall |
|---|---|---|---|---|---|---|
| Logistic regression | 23 | 17 | 72 | 888 | 0.575 | 0.242 |
| Decision tree | 20 | 20 | 75 | 885 | 0.500 | 0.211 |

Chosen: **logistic regression**. It scored the 2024 returns; the 20 on the list are marked `selected = 1` in `outputs/new_returns_list.csv`. A check table (cutoff score, number above, number equal, number flagged) is in `outputs/check_table.csv`. The tree had 31 returns tied at its cut score; the chosen model had just 1 at each cut.

## Step 5: Make the list defensible (section 5)

**Top 2024 return: HN-2024-0241.** The given SHAP `pushes` cell shows why: its deduction (48,610) is about 2.8 times its AGI (17,130), the biggest push up (+8.2 log-odds). Wages fell 39,450 from last year (+1.05) and total tax is 0 (+0.70). Low AGI pushed it down a bit (-0.81). This is a reason to look, not a finding about the taxpayer.

**Groups A and B on 2023:** A 28 of 663 selected (4.22%), B 12 of 337 (3.56%), gap 0.66 percentage points. A also had slightly more real changes (9.8% vs 8.9%). The numbers show a small difference but not its cause.

## Step 6: Choose the technique for two tasks (SUBMISSION.md)

* **Cover-sheet summary:** use **prompting** a language model. No labelled past summaries exist, so there is nothing to train on. The examiner reviews and signs every summary, because a wrong summary can mislead.
* **Payment-plan letters to 3 teams:** use a **trained classifier**. There are 6,000 labelled letters, it is cheap to run on about 40 letters a week, and a wrong team only causes a delay. The mail room checks low-confidence letters and teams send back misrouted ones.

Section 6 cell also checks that `runs.csv`, `holdout_predictions.csv` and `new_returns_list.csv` agree with each other (counts, precision, 40/20 flags) and prints versions. All checks passed.

## What I changed

* `notebook`: filled the 6 "Your work here" cells (sections 1-6). Given cells were not changed.
* `SUBMISSION.md`: filled every section with the numbers from this run.
* `outputs/`: runs.csv, holdout_predictions.csv, new_returns_list.csv, check_table.csv, group_rates_2023.csv.
* `Note_Ram.md`: this note.
* **Nothing was committed or pushed.**

## What you still need to do

1. Read the reasons in SUBMISSION.md and change them to your own words (the trainer may ask you to explain them).
2. Commit and push the notebook, save the commit SHA.
3. Run the notebook top to bottom from that commit (new run IDs will appear), then update the run IDs/numbers in SUBMISSION.md if they change, fill the SHA, and commit the report and outputs.
4. Decide whether to commit Note_Ram.md (it is only for you).
