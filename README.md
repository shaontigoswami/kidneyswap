# KidneySwap

Kidney exchange matching with machine learning, optimization, a fairness slider, a replay test and a 12-month digital twin.

> **Simulated data. Educational demo. Not a medical tool.**

**Live demo:** https://kidneyswap.streamlit.app

---

## The problem

Many kidney patients have a family member or friend who is willing to donate, but their blood or tissue does not match.
If pair A's donor fits pair B's patient, and pair B's donor fits pair A's patient, the two pairs can **swap**.
A kidney exchange looks at many pairs at once and finds the best set of swaps.

- **Who has this problem?** Patients with an incompatible donor, and the hospital transplant teams who try to match them.
- **Why it matters:** every extra match is one more person off dialysis. Finding the best set of swaps by hand is very hard,
  because the number of possible swap loops grows very fast.
- Swaps happen in **loops of 2 or 3 pairs** only. All surgeries in a loop happen at the same time, and if one person drops out,
  the whole loop fails.

## What makes this project different

1. **ML predicts the chance each match really succeeds** (logistic regression, compared against a random forest).
2. The optimizer can pick swaps that give the most **expected successful** transplants, not just the most transplants.
3. A **fairness slider** gives extra priority to hard-to-match (high-PRA) patients.
4. A **replay test** checks the choices against the true hidden rule, not against the model's own guesses.
5. A **digital twin** runs the whole programme for 12 months to compare matching policies.
6. **One-command automation** with a data check, an HTML report and an alert.

## Pipeline

```mermaid
flowchart LR
    A[1. Data in<br/>pairs CSV] --> B[2. Data check<br/>stop if bad]
    B --> C[3. ML<br/>success chance]
    C --> D[4. Graph<br/>+ swap loops]
    D --> E[5. Optimize<br/>PuLP + CBC]
    E --> F[6. Replay proof<br/>true rule, 1000x]
    F --> G[7. Digital twin<br/>12 months]
    G --> H[8. Report + alert]
```

## How it works (simple English)

- **Pairs** (`data.py`): each patient has a donor who does not fit them, because the blood type is wrong or because the
  patient's body would attack that kidney (a *positive crossmatch*). Each person has a blood type, an age, and 6 HLA tissue markers.
  Each patient also has a PRA level (how sensitive their immune system is).
- **Past results** (`data.py`): a simulated history of 2000 past transplants. Success comes from a *hidden rule*
  (high PRA, a big age gap, an older donor and more HLA mismatch all lower the chance) **plus a random coin flip**.
  In a real hospital this would be real past results.
- **ML** (`model.py`): logistic regression and a random forest both learn from 75% of the history and are tested on the other 25%.
  The one with the higher **ROC AUC** is used.
- **Graph** (`model.py`): dot = pair. Arrow from A to B = A's donor can give to B's patient (the blood fits and the crossmatch is negative).
  Each arrow stores the predicted success chance.
- **Loops** (`model.py`): our own simple loop finder for loops of 2 and 3. Each loop is kept once, by starting at its smallest ID.
  The result was checked against NetworkX.
- **Optimize** (`model.py`): integer programming with PuLP and the free CBC solver. One yes/no variable per loop, and each pair can be
  in at most one chosen loop.
  - `count` mode: the most transplants.
  - `expected` mode: the most (loop length × chance that every transplant in the loop works).
  - Fairness: a bonus for each high-PRA patient helped.
- **Greedy baseline**: take the best loop, then the next one that does not clash, and so on.

## Results (real numbers from actual runs)

### 1. ML model: logistic regression vs random forest (same 500-row test set)

| Model | Accuracy | ROC AUC |
|---|---|---|
| **Logistic regression** (used) | 0.716 | **0.738** |
| Random forest | 0.724 | 0.712 |
| Always say "success" | 0.635 | - |

Random forest has slightly higher accuracy, but logistic regression **ranks** matches better (higher AUC).
The optimizer uses the chances, so AUC is the right score here. The hidden rule is one smooth formula, which is exactly
the shape logistic regression learns.

**Before and after adding HLA mismatch** (logistic regression):

| | Inputs | Accuracy | ROC AUC |
|---|---|---|---|
| Before | 4 (no HLA) | 0.666 | 0.694 |
| After | 5 (with HLA mismatch) | 0.716 | 0.738 |

Note: HLA mismatch was added to the hidden rule *and* to the model inputs, so the history itself also changed.
The random coin flip was kept, so the outcome still has realistic randomness.

### 2. Learning curve (logistic regression, one fixed 5000-row test set)

| Training rows | 100 | 500 | 2000 | 10000 | 50000 |
|---|---|---|---|---|---|
| Test ROC AUC | 0.709 | 0.718 | 0.722 | 0.723 | 0.723 |

The **ceiling** (the AUC you get from knowing the true hidden rule exactly) is **0.723**. After about 2000 rows, more data cannot help,
because what is left is pure randomness.

### 3. Greedy vs optimal (60 pairs, seed 42, loops up to 3)

The graph has 808 possible donations and 440 loops (59 two-way, 381 three-way).

| Method | Mode | Fairness | Transplants | Expected successful | High-PRA helped |
|---|---|---|---|---|---|
| Greedy | count | 0 | 26 | 8.25 | 4 |
| **Optimal** | count | 0 | **31** | 11.41 | 5 |
| Greedy | expected | 0 | 24 | 11.92 | 3 |
| **Optimal** | expected | 0 | 27 | **14.52** | 3 |
| Optimal | expected | 1 | 30 | 12.40 | 7 |
| Optimal | expected | 2 | 29 | 11.20 | 8 |

### 4. Replay test (the proof): 20 random exchanges × 1000 replays with the true rule

| Mode | Planned transplants (avg) | Real successful (avg) | Range |
|---|---|---|---|
| count | 33.65 | 10.08 | 5.49 - 13.37 |
| **expected** | 29.85 | **13.98** | 8.52 - 18.90 |

Expected mode plans fewer transplants, but **more of them really succeed**. It won in **20 of 20** exchanges.
A loop counts only if every transplant in it works, which is the same rule the optimizer uses.

### 5. Digital twin: 12 months, average over 10 random worlds

Start with 30 waiting pairs. Each month about 8 new pairs arrive and about 3% of waiting pairs drop out.
Failed loops return to the pool.

| Policy | Real successful | Range | Avg wait (months) | High-PRA helped |
|---|---|---|---|---|
| (a) Monthly + count | 52.6 | 42 - 65 | 2.65 | 11.0 |
| (b) Monthly + expected | 51.7 | 44 - 64 | 2.08 | 9.5 |
| (c) Monthly + expected + fairness 1 | **53.5** | 43 - 70 | 2.64 | **14.0** |
| (d) Every 3 months + expected | 44.2 | 36 - 51 | 3.50 | 6.5 |

Honest reading:
- **Matching every 3 months is clearly worst.** It was below monthly expected matching in 9 of 10 worlds.
- **Count vs expected is about a tie over 12 months.** Expected won in 4 worlds, lost in 5 and tied in 1. In the one-shot replay test,
  expected mode clearly won. But in the twin, a failed loop is not the end, because those pairs try again next month.
- **Fairness 1 helped the most high-PRA patients** (14.0 vs 9.5) without losing total successes on average.
  It beat count mode in 6 of 10 worlds.
- The ranges overlap a lot, so small differences should not be over-claimed.

## Who is the customer?

**Hospital transplant coordinators** who run, or take part in, a paired kidney exchange programme.

- **Their pain:** many incompatible pairs, too many possible loops to check by hand, swaps that fall apart, and hard-to-match
  patients who wait the longest.
- **Useful?** Yes. It finds more swaps than greedy matching, can favour swaps that are likely to succeed, and shows the fairness trade-off clearly.
- **Buildable?** Yes as a demo. A real tool would need real outcome data, real lab results (crossmatch, HLA), medical review and approval.
- **Who pays?** Usually national or regional transplant programmes, or hospital networks, since they run the exchange for many hospitals together.

## What I learned

- **Accuracy can fool you.** I first tested a real public dataset of kidney transplant recipients (2014-2019, 436 patients, CSV, CC BY 4.0).
  It had only 31 graft losses. Logistic regression (donor age, age gap, PRA level, HLA mismatch) scored **94.3% accuracy**,
  but always saying "success" also scored 94.3%. Its **ROC AUC was 0.535**, close to guessing, and every predicted chance fell between 0.82 and 0.98.
  With so few failures there was almost nothing to learn, so I used simulated history to show the method.
  The real dataset is not included in this repo.
- **Predictions are not proof.** The replay test checks choices against the true rule.
- **One-shot results can change over time.** Expected mode won every one-shot replay, but over 12 months, with retries, it only tied count mode.
- **Blood rules alone made a useless pool.** O donors fit everyone, so they never joined, and 46 of 60 patients could not be matched.
  Adding tissue incompatibility (crossmatch) fixed this and made high-PRA patients truly harder to match.

## Limitations

- All patient data and the "hidden rule" are **simulated**.
- Medical rules are **simplified**. For example, there are only 6 possible HLA markers per place, while real life has hundreds.
  Crossmatch rates by PRA are approximate.
- The pools are small (20 to 100 pairs). There are no altruistic donors or chains.
- The digital twin has simple assumptions: fixed arrival and drop-out rates, and failed loops simply retry.
- **Not a medical tool.**

## Credits

- Abraham, D. J., Blum, A., & Sandholm, T. (2007). *Clearing Algorithms for Barter Exchange Markets: Enabling Nationwide Kidney Exchanges.*
  ACM Conference on Electronic Commerce (EC 2007). This project is a small, simplified educational version of the idea.
- Real dataset used only for the "What I learned" test: Chukwu, Chukwuma Austin (2025). *Outcomes of Basiliximab and Alemtuzumab Induction
  in Kidney Allograft Recipients with matched immunological risk profile; a retrospective matched cohort study.* Mendeley Data, V1.
  DOI: [10.17632/3vdszzmz2n.1](https://doi.org/10.17632/3vdszzmz2n.1). License: CC BY 4.0. It was used for one evaluation only, was not changed, and is not redistributed here.

## How to run locally

Needs **Python 3.12 or newer** (tested on Python 3.14, Windows).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt

streamlit run app.py              # the web app
python run_pipeline.py            # one-command matching job -> reports/report_<date>.html + alert
python model.py                   # model comparison + replay test -> results/
python twin.py                    # 12-month digital twin -> results/
```

To use the notebook: `pip install jupyter`, then `jupyter notebook notebook.ipynb`.

On Streamlit Community Cloud, choose **Python 3.12 or newer** in "Advanced settings".

## Files

| File | What it does |
|---|---|
| `data.py` | Simulated pairs, HLA, crossmatch chances, match history, and the hidden true rule |
| `model.py` | ML (logistic regression vs random forest), graph, loop finder, optimizer, greedy, replay test |
| `twin.py` | 12-month digital twin and policy comparison |
| `run_pipeline.py` | One-command job: load, check, predict, optimize, report, alert |
| `app.py` | Streamlit web page with 4 tabs |
| `notebook.ipynb` | Step-by-step learning notebook with saved outputs and interview questions |
| `data/new_pairs.csv` | Sample input for the pipeline (simulated) |
| `results/*.csv` | Saved results from `model.py` and `twin.py` (used by the app) |
