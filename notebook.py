# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# DBTITLE 1,Outcome 1: label, counts and baseline
# Outcome 1: know the group's result (rule 4: only a closed examination has a result).
import numpy as np
import pandas as pd

# Pinned input versions (Catalog Explorer > History). Rows sorted by return_id so every run sees the same order.
CLOSED_VERSION, NEW_VERSION = 34, 13
SEED = 42
closed = (spark.read.option("versionAsOf", CLOSED_VERSION).table(CLOSED_TABLE)
          .toPandas().sort_values("return_id").reset_index(drop=True))
new = (spark.read.option("versionAsOf", NEW_VERSION).table(NEW_TABLE)
       .toPandas().sort_values("return_id").reset_index(drop=True))
assert closed.return_id.is_unique and new.return_id.is_unique and len(new) == 500

# The label records whether a CLOSED examination ended with a change to the tax (change = 1) or not (no change = 0).
# An empty exam_result means the examination had not closed: it is neither outcome, so those rows are left out.
print("exam_result values by tax year, before training (NaN = not closed):")
display(pd.crosstab(closed.tax_year, closed.exam_result.fillna("(empty: not closed)"), margins=True))

eligible = closed[closed.exam_result.isin(["change", "no change"])].copy()
eligible["actual_change"] = (eligible.exam_result == "change").astype(int)
train = eligible[eligible.tax_year.between(2020, 2022)].reset_index(drop=True)   # rule 5: learn
hold = eligible[eligible.tax_year == 2023].reset_index(drop=True)                 # rule 5: judge

# Accuracy every candidate must beat: always predict the majority class learned on 2020-2022, measured on 2023.
majority_label = int(train.actual_change.mean() >= 0.5)
baseline_accuracy = float((hold.actual_change == majority_label).mean())
baseline_info = {
    "learn_years": "2020-2022", "learn_rows": len(train), "learn_change_rate": round(train.actual_change.mean(), 4),
    "majority_class": "change" if majority_label else "no change",
    "measure_year": 2023, "measure_rows": len(hold), "baseline_accuracy": round(baseline_accuracy, 4),
}
print(baseline_info)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# DBTITLE 1,Outcome 2: features
# Outcome 2: what the model may learn from (rules 1-3).
# Every kept feature comes from the filed Form 1040 or from records written BEFORE this year's return is filed,
# so it is known when a new return is scored.
FEATURE_NOTES = {
    "wages_amt":            "Form 1040 body, at filing: income level",
    "wages_prior_year_amt": "previous year's Form 1040, before filing: earlier income",
    "wage_change_amt":      "wages_amt - wages_prior_year_amt, both known at filing: sudden income drops",
    "agi_amt":              "Form 1040 body, at filing: total income after adjustments",
    "deduction_amt":        "Form 1040 body, at filing: size of the deduction claimed",
    "deduction_to_agi":     "deduction_amt / agi_amt, at filing: deduction large for the income",
    "total_tax_amt":        "Form 1040 body, at filing: tax reported",
    "withholding_amt":      "Form 1040 body, at filing: tax withheld (empty filled with the 2020-2022 median)",
    "withholding_missing":  "1 where the extract holds no withholding amount, so empty and a true 0 stay different",
    "prior_year_amended":   "group's filing records, before this year's return is filed",
}
FEATURES = list(FEATURE_NOTES)
LEFT_OUT = ("Left out: return_id (identifier), filer_zip (where the filer lives, rule 2), synthetic_group (rule 3), "
            "posted_adjustment_amt (written when a case closes, after selection: leaks the result, rule 1), "
            "tax_year (a period label, not a property of the return), exam_result (the label).")

# The only step fitted to data (the withholding median) is learned from 2020-2022 rows only (rule 5).
WITHHOLDING_FILL = float(train.withholding_amt.median())

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.return_id.values)
    X.index.name = "return_id"
    X["wages_amt"] = df.wages_amt.values.astype(float)
    X["wages_prior_year_amt"] = df.wages_prior_year_amt.values.astype(float)
    X["wage_change_amt"] = X.wages_amt - X.wages_prior_year_amt
    X["agi_amt"] = df.agi_amt.values.astype(float)
    X["deduction_amt"] = df.deduction_amt.values.astype(float)
    X["deduction_to_agi"] = X.deduction_amt / X.agi_amt.clip(lower=1.0)
    X["total_tax_amt"] = df.total_tax_amt.values.astype(float)
    X["withholding_missing"] = df.withholding_amt.isna().values.astype(int)
    X["withholding_amt"] = df.withholding_amt.fillna(WITHHOLDING_FILL).values.astype(float)
    X["prior_year_amended"] = df.prior_year_amended.values.astype(int)
    return X[FEATURES]

X_train, y_train = make_features(train), train.actual_change.values
X_hold, y_hold = make_features(hold), hold.actual_change.values
X_2024 = make_features(new)
assert not X_train.isna().any().any() and not X_hold.isna().any().any() and not X_2024.isna().any().any()
assert not set(FEATURES) & {"filer_zip", "synthetic_group", "posted_adjustment_amt", "return_id"}
print("Withholding empty (train / 2023 / 2024):", X_train.withholding_missing.sum(), X_hold.withholding_missing.sum(),
      X_2024.withholding_missing.sum(), "| true zeros in train:", int((train.withholding_amt == 0).sum()))
print(LEFT_OUT)
display(pd.DataFrame({"feature": FEATURES, "source, reason and timing": FEATURE_NOTES.values()}))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# DBTITLE 1,Outcome 3: train and record two candidates
# Outcome 3: two candidates of different model types, each its own MLflow run (rules 5 and 6).
import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

CAPACITY_RATE = 4 / 100

def capacity_select(ids, scores, rate=CAPACITY_RATE):
    """Rule 7: flag the top floor(n * 4/100) scores. Ties at the cut are broken by return_id ascending,
    so the list never holds more than capacity. Returns flags plus the facts for the check table."""
    order = pd.DataFrame({"return_id": ids, "score": scores}).sort_values(
        ["score", "return_id"], ascending=[False, True], kind="mergesort")
    k = int(len(order) * rate)
    cutoff = float(order.score.iloc[k - 1])
    chosen = set(order.return_id.iloc[:k])
    flags = np.array([1 if r in chosen else 0 for r in ids])
    facts = {"batch_size": len(order), "capacity": k, "capacity_cutoff": cutoff,
             "n_above_cutoff": int((order.score > cutoff).sum()), "n_equal_cutoff": int((order.score == cutoff).sum()),
             "n_flagged": int(flags.sum())}
    return flags, facts, order

candidates = {
    "logistic_regression": Pipeline([("scale", StandardScaler()),
                                     ("model", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED))]),
    "decision_tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=25, class_weight="balanced", random_state=SEED),
}

mlflow.set_experiment(EXPERIMENT)
results = {}
for name, model in candidates.items():
    model.fit(X_train, y_train)
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    assert list(est.classes_) == [0, 1]
    score = model.predict_proba(X_hold)[:, 1]                 # positive class = change
    flags, facts, _ = capacity_select(hold.return_id.values, score)
    tn, fp, fn, tp = confusion_matrix(y_hold, flags, labels=[0, 1]).ravel()
    metrics = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
               "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
               "accuracy_at_capacity": (tp + tn) / len(y_hold), "baseline_accuracy": baseline_accuracy,
               "accuracy_at_0_5": float(((score >= 0.5).astype(int) == y_hold).mean()),
               "roc_auc": roc_auc_score(y_hold, score), "average_precision": average_precision_score(y_hold, score),
               "capacity_cutoff": facts["capacity_cutoff"], "n_equal_cutoff": facts["n_equal_cutoff"],
               "n_flagged": facts["n_flagged"]}
    params = {"model_type": type(est).__name__, "train_years": "2020-2022", "holdout_year": "2023",
              "train_rows": len(X_train), "holdout_rows": len(X_hold), "features": ",".join(FEATURES),
              "measure": "confusion counts of capacity flags (4 per 100, tie by return_id asc); accuracy vs majority baseline",
              "closed_version": CLOSED_VERSION, "new_version": NEW_VERSION, "seed": SEED,
              "class_weight": "balanced", "withholding_fill": WITHHOLDING_FILL}
    params.update({k: v for k, v in est.get_params().items() if k in ("C", "max_depth", "min_samples_leaf", "max_iter")})
    with mlflow.start_run(run_name=f"harbor_{name}") as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    results[name] = {"model": model, "run_id": run.info.run_id, "score": score, "flags": flags,
                     "facts": facts, "metrics": metrics}

run_ids = {n: r["run_id"] for n, r in results.items()}
print(run_ids)
# Compare from what the runs recorded, beside the baseline accuracy.
recorded = mlflow.search_runs(experiment_names=[EXPERIMENT],
                              filter_string="attributes.run_id IN (" + ", ".join(f"'{r}'" for r in run_ids.values()) + ")")
cols = ["tags.mlflow.runName", "params.model_type"] + [f"metrics.{m}" for m in
        ["baseline_accuracy", "accuracy_at_capacity", "accuracy_at_0_5", "roc_auc", "average_precision", "tp", "fp", "fn", "tn", "precision", "recall"]]
display(recorded[cols])

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# DBTITLE 1,Outcome 4: errors, choice, 2024 list and exports
# Outcome 4: set the group's list (rule 7).
# Export this execution's two runs (helper defined above), read back from MLflow.
export_candidate_runs(run_ids["logistic_regression"], run_ids["decision_tree"])

# Which error costs more FOR THIS GROUP:
ERROR_SENTENCE = (
    "For Harbor a missed change (false negative) costs more than a no-change examination (false positive): "
    "the examiners' hours for 4 returns in 100 are spent whatever the list says, so a slot given to a no-change "
    "return costs about six hours that were already budgeted, while every changed return left unopened keeps the "
    "tax as filed and is counted as missed in the director's yearly report. So we fill the whole capacity and choose "
    "the candidate that finds the most changes (highest recall) inside it; precision breaks a tie.")
print(ERROR_SENTENCE)

compare = pd.DataFrame({n: {**{k: r["metrics"][k] for k in ("tp", "fp", "fn", "tn", "precision", "recall", "accuracy_at_capacity")},
                            "beats_baseline": r["metrics"]["accuracy_at_capacity"] > baseline_accuracy, **r["facts"]}
                        for n, r in results.items()}).T
display(compare.reset_index(names="candidate"))

# The sentence decides: most changes found at capacity, then precision; must beat the baseline accuracy.
chosen_name = max(results, key=lambda n: (results[n]["metrics"]["accuracy_at_capacity"] > baseline_accuracy,
                                          results[n]["metrics"]["recall"], results[n]["metrics"]["precision"]))
chosen = results[chosen_name]
CHOSEN_RUN_ID = chosen["run_id"]
print("Chosen:", chosen_name, CHOSEN_RUN_ID)

# Score the 2024 returns with the chosen candidate; same capacity rule and tie rule.
score_2024 = chosen["model"].predict_proba(X_2024)[:, 1]
flags_2024, facts_2024, order_2024 = capacity_select(new.return_id.values, score_2024)
new_list = (pd.DataFrame({"return_id": new.return_id.values, "change_score": score_2024, "selected": flags_2024})
            .set_index("return_id").loc[order_2024.return_id].reset_index())
assert new_list.selected.sum() == facts_2024["capacity"] == 20 and new_list.selected.iloc[:20].all()

# Exports, written from the arrays used to evaluate / serve, at full precision.
OUTPUTS.mkdir(exist_ok=True)
holdout_predictions = pd.concat([pd.DataFrame({"run_id": r["run_id"], "return_id": hold.return_id.values,
                                               "change_score": r["score"], "selected": r["flags"],
                                               "actual_change": y_hold}) for r in results.values()], ignore_index=True)
holdout_predictions.to_csv(OUTPUTS / "holdout_predictions.csv", index=False, float_format="%.17g")
new_list.to_csv(OUTPUTS / "new_returns_list.csv", index=False, float_format="%.17g")

# Check table for the report.
check_rows = [{"what": "majority baseline: learn", "years": "2020-2022", "eligible_rows": len(train)},
              {"what": "majority baseline: measure", "years": "2023", "eligible_rows": len(hold),
               "note": f"accuracy {baseline_accuracy:.3f} predicting 'no change'"}]
for n, r in results.items():
    check_rows.append({"what": f"{n} on 2023", "years": "2023", "eligible_rows": len(hold), **r["facts"]})
check_rows.append({"what": f"{chosen_name} (chosen) on 2024", "years": "2024", "eligible_rows": len(new), **facts_2024})
check_table = pd.DataFrame(check_rows)
check_table.to_csv(OUTPUTS / "check_table.csv", index=False, float_format="%.17g")
print("Tie rule: highest score first; returns sharing the score at the cut are taken in return_id order "
      "(ascending) until capacity is reached. An examiner may swap a tied return for another tied one.")
display(check_table)
display(new_list.head(25))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# DBTITLE 1,Outcome 5: explain the top return and compare groups
# Outcome 5: make the list defensible (rules 3 and 8).
# 1) What moved the score of the return at the top of the 2024 list.
top_return_id = new_list.return_id.iloc[0]
top_pushes = pushes(chosen["model"], X_train, X_2024.loc[[top_return_id], X_train.columns])
print("Top 2024 return:", top_return_id, "score", round(float(new_list.change_score.iloc[0]), 4))
display(top_pushes)

# 2) Groups A and B (used only here, never as a feature): chosen candidate's final 2023 flags.
group_view = pd.DataFrame({"synthetic_group": hold.synthetic_group.values, "selected": chosen["flags"],
                           "actual_change": y_hold})
group_rates = group_view.groupby("synthetic_group").agg(eligible_closed=("selected", "size"),
                                                        selected=("selected", "sum"),
                                                        actual_changes=("actual_change", "sum"))
group_rates["selection_rate_pct"] = 100 * group_rates.selected / group_rates.eligible_closed
group_rates["change_rate_pct"] = 100 * group_rates.actual_changes / group_rates.eligible_closed
gap_pp = group_rates.selection_rate_pct.max() - group_rates.selection_rate_pct.min()
group_rates.reset_index().to_csv(OUTPUTS / "group_rates_2023.csv", index=False)
display(group_rates.reset_index())
print(f"Gap in selection rate: {gap_pp:.2f} percentage points (higher minus lower). "
      "This shows a difference, not its cause; it needs a reason before anyone relies on the list.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# DBTITLE 1,Outcome 6: consistency checks and versions for the report
# Outcome 6 decisions (summary vs trained model) are written in SUBMISSION.md.
# Here: check that the exports agree with each other and with MLflow, and print what the report needs.
import sys, sklearn, shap
runs_csv = pd.read_csv(OUTPUTS / "runs.csv")
hp = pd.read_csv(OUTPUTS / "holdout_predictions.csv")
nl = pd.read_csv(OUTPUTS / "new_returns_list.csv")
assert set(runs_csv.run_id) == set(hp.run_id) == set(run_ids.values()) and len(hp) == 2 * len(hold)
for _, row in runs_csv.iterrows():
    part = hp[hp.run_id == row.run_id]
    counts = {"tp": ((part.selected == 1) & (part.actual_change == 1)).sum(),
              "fp": ((part.selected == 1) & (part.actual_change == 0)).sum(),
              "fn": ((part.selected == 0) & (part.actual_change == 1)).sum(),
              "tn": ((part.selected == 0) & (part.actual_change == 0)).sum()}
    for k, v in counts.items():
        assert v == row[f"metrics.{k}"], (row.run_name, k)
    assert part.selected.sum() == int(len(part) * CAPACITY_RATE)
    assert abs(counts["tp"] / (counts["tp"] + counts["fp"]) - row["metrics.precision"]) < 1e-12
assert len(nl) == 500 and nl.selected.sum() == 20 and nl.change_score.is_monotonic_decreasing
assert not any(c for c in runs_csv.columns if "user" in c.lower() or "notebookpath" in c.lower())
print("All export checks passed.")
print({"python": sys.version.split()[0], "sklearn": sklearn.__version__, "mlflow": mlflow.__version__,
       "shap": shap.__version__, "pandas": pd.__version__, "numpy": np.__version__,
       "closed_version": CLOSED_VERSION, "new_version": NEW_VERSION, "seed": SEED,
       "chosen": chosen_name, "chosen_run_id": CHOSEN_RUN_ID, "run_ids": run_ids})
display(runs_csv)