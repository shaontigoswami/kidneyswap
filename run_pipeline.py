"""
run_pipeline.py - the whole matching job with ONE command:

    python run_pipeline.py

Steps:
  1. load data/new_pairs.csv (a sample file is made if it does not exist)
  2. check the data (missing values, wrong blood types, duplicate IDs, ...) - stop if anything is bad
  3. ML predicts the success chance of every possible donation
  4. the optimizer picks the best swap loops
  5. save an HTML report to the reports/ folder
  6. print an ALERT listing high-PRA patients who have waited more than 6 months

Simulated data. Educational demo. Not a medical tool.
"""

import os
import sys
from datetime import date

import numpy as np
import pandas as pd

from data import BLOOD_TYPES, PRA_LEVELS, make_match_history, make_pairs
from model import build_graph, cycle_success_chance, find_cycles, solve_optimal, summarize, train_success_model

INPUT_FILE = "data/new_pairs.csv"
REPORT_FOLDER = "reports"
MODE = "expected"          # choose swaps by expected successful transplants
FAIRNESS_WEIGHT = 1.0      # extra priority for high-PRA patients
MAX_CYCLE_LENGTH = 3
ALERT_MONTHS = 6           # alert if a high-PRA patient waited longer than this

REQUIRED_COLUMNS = ["pair_id", "patient_blood", "donor_blood", "patient_age", "donor_age",
                    "patient_pra", "patient_hla", "donor_hla", "months_waiting"]


# Makes a sample input file (40 simulated pairs + how many months each has waited).
def make_sample_file(path):
    pairs = make_pairs(40, seed=7)
    pairs["months_waiting"] = np.random.default_rng(7).integers(0, 19, size=len(pairs))  # 0 to 18 months
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pairs.to_csv(path, index=False)
    print(f"Made a sample input file: {path}")


# Checks the input table. Returns a list of problems in plain English (empty list = all good).
def check_data(df):
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        return [f"Missing columns: {missing_cols}"]

    problems = []
    empty = df[REQUIRED_COLUMNS].isna().sum()
    for col, count in empty.items():
        if count > 0:
            problems.append(f"Column '{col}' has {count} missing value(s).")

    for col in ["patient_blood", "donor_blood"]:
        bad = df.loc[~df[col].isin(BLOOD_TYPES), "pair_id"].tolist()
        if bad:
            problems.append(f"Invalid blood type in '{col}' for pair_id {bad} (allowed: {BLOOD_TYPES}).")

    bad_pra = df.loc[~df["patient_pra"].isin(PRA_LEVELS), "pair_id"].tolist()
    if bad_pra:
        problems.append(f"Invalid PRA for pair_id {bad_pra} (allowed: {PRA_LEVELS}).")

    duplicates = df.loc[df["pair_id"].duplicated(), "pair_id"].tolist()
    if duplicates:
        problems.append(f"Duplicate pair_id: {duplicates}.")

    for col in ["patient_age", "donor_age", "months_waiting"]:
        numbers = pd.to_numeric(df[col].dropna(), errors="coerce")  # missing values are reported above
        if numbers.isna().any() or (numbers < 0).any() or (numbers > 120).any():
            problems.append(f"Column '{col}' must contain numbers between 0 and 120.")

    for col in ["patient_hla", "donor_hla"]:
        bad_hla = df.loc[df[col].astype(str).str.split().str.len() != 6, "pair_id"].tolist()
        if bad_hla:
            problems.append(f"'{col}' must have exactly 6 markers for pair_id {bad_hla}.")

    return problems


# Writes a simple HTML report: summary numbers + one table row per chosen swap loop.
def save_report(chosen, graph, summary, alert_df, path):
    rows = []
    for k, cycle in enumerate(chosen, start=1):
        route = " -> ".join(str(p) for p in cycle) + f" -> {cycle[0]}"
        rows.append({
            "loop": k,
            "pairs (donor of each gives to the next)": route,
            "size": len(cycle),
            "predicted chance all succeed": round(cycle_success_chance(cycle, graph), 3),
            "high-PRA patients": sum(graph.nodes[p]["patient_pra"] == "high" for p in cycle),
        })
    swaps_html = pd.DataFrame(rows).to_html(index=False) if rows else "<p>No swaps found.</p>"
    alert_html = alert_df.to_html(index=False) if len(alert_df) else "<p>No alerts.</p>"

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>KidneySwap report {date.today()}</title>
<style>body{{font-family:sans-serif;margin:24px;max-width:900px}} table{{border-collapse:collapse}}
td,th{{border:1px solid #ccc;padding:4px 8px}} .note{{color:#a00}}</style></head><body>
<h1>KidneySwap matching report</h1>
<p class="note">Simulated data. Educational demo. Not a medical tool.</p>
<p>Date: {date.today()} | Mode: {MODE} | Fairness weight: {FAIRNESS_WEIGHT} | Max loop size: {MAX_CYCLE_LENGTH}</p>
<h2>Summary</h2>
<ul>
<li>Pairs in pool: {graph.number_of_nodes()}</li>
<li>Planned transplants: {summary['transplants']}</li>
<li>Expected successful transplants (ML prediction): {summary['expected_successful']}</li>
<li>High-PRA patients helped: {summary['high_pra_helped']}</li>
</ul>
<h2>Chosen swap loops</h2>
{swaps_html}
<h2>Alert: high-PRA patients waiting more than {ALERT_MONTHS} months</h2>
{alert_html}
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


# Runs all the steps in order.
def main():
    # 1. Load data.
    if not os.path.exists(INPUT_FILE):
        make_sample_file(INPUT_FILE)
    pairs = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(pairs)} pairs from {INPUT_FILE}")

    # 2. Check data. Stop with a clear message if anything is wrong.
    problems = check_data(pairs)
    if problems:
        print("DATA CHECK FAILED. Please fix these problems and run again:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("Data check passed.")

    # 3. ML: train on past results, then predict every possible donation.
    model, model_name, results = train_success_model(make_match_history(2000, seed=0))
    print(f"ML model: {model_name} (test ROC AUC {results['roc_auc'].max()})")
    graph = build_graph(pairs, model)

    # 4. Optimize.
    cycles = find_cycles(graph, MAX_CYCLE_LENGTH)
    chosen = solve_optimal(pairs, cycles, graph, MODE, FAIRNESS_WEIGHT)
    summary = summarize(chosen, graph)
    print(f"Chosen loops: {len(chosen)} | planned transplants: {summary['transplants']} | "
          f"expected successful: {summary['expected_successful']} | high-PRA helped: {summary['high_pra_helped']}")

    # 6 (prepared first, because the report also shows it). High-PRA patients waiting too long.
    matched = {p for c in chosen for p in c}
    alert = pairs[(pairs["patient_pra"] == "high") & (pairs["months_waiting"] > ALERT_MONTHS)]
    alert = alert[["pair_id", "patient_blood", "months_waiting"]].copy()
    alert["matched_today"] = ["yes" if p in matched else "no" for p in alert["pair_id"]]

    # 5. Save the report.
    os.makedirs(REPORT_FOLDER, exist_ok=True)
    report_path = os.path.join(REPORT_FOLDER, f"report_{date.today()}.html")
    save_report(chosen, graph, summary, alert, report_path)
    print(f"Report saved: {report_path}")

    # 6. Print the alert.
    if len(alert):
        print(f"\nALERT: {len(alert)} high-PRA patient(s) have waited more than {ALERT_MONTHS} months:")
        print(alert.to_string(index=False))
    else:
        print(f"\nNo high-PRA patients have waited more than {ALERT_MONTHS} months.")


if __name__ == "__main__":
    main()
