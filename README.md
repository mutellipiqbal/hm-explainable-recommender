# Explainable Two-Stage Hybrid Recommender for E-commerce

**MSAI-699 Capstone · University of the Cumberlands · Fall 2026**
Author: **Yikebali Mutalipu** · Instructor: Dr. Gamini Bulumulle

This project builds and tests a recommender that picks the 12 products each customer should see, explains every pick in plain language, and is cheap enough to run daily. It uses 31.8 million real purchases from the [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) dataset on Kaggle.

![System overview](reports/figures/system_overview.png)

## Key results

All numbers come from the saved result files in [`results/`](results/).

| Model | CV MAP@12 (4 folds) | Test-week MAP@12 | Hit rate (test) | Spend captured (test) |
|---|---|---|---|---|
| Rules blend (best Week 3 baseline) | 0.0229 | 0.02639 | 10.1% | 4.4% |
| LambdaRank, tuned, with age (Week 4) | 0.0280 | – | – | – |
| Production ranker, no age (Week 4) | 0.0273 | 0.03186 | 12.9% | 5.7% |
| **Final ranker, no age + wider candidates (Week 6)** | **0.0276** | **0.03209** | **13.0%** | **6.0%** |

- **+21.6% MAP@12 over the best baseline** on the held-out week (Sep 16–22, 2020), which was scored once. The share of buyers who bought a recommended item rose by 29%, and the share of spending captured rose by 34%.
- **Statistically tested:** the wider candidates beat the Week 4 model by +1.15% (95% bootstrap CI +0.68% to +1.68%). A simulated 50/50 A/B test raised hit rate from 9.18% to 11.64% (p < 0.001).
- **Reproducible:** rerunning Week 4 reproduced its MAP@12 to the last digit (0.027340439636383315). Three training seeds agree within 0.24%.
- **Explainable:** every item gets a reason code from its SHAP values. Blanking the feature behind a reason pushes the item out of the top 12 in 87% of cases.
- **Fair by design:** age is excluded from the production model (it would add 2.4%), and accuracy is reported by age group.
- **Main finding of the error analysis:** 91.6% of missed purchases are lost in candidate retrieval, not in ranking. When a purchase reaches the ranker, it lands in the top 12 54% of the time.

![Results and SHAP](reports/figures/results_and_shap.png)

## How it works

1. **Stage 1, candidates (about 70 per customer).** Six sources each propose items:
   - buy again
   - bought together (same basket)
   - implicit ALS matrix factorization
   - trending (time-decayed popularity)
   - new arrivals
   - text similarity (TF-IDF + SVD of product descriptions)
2. **Stage 2, ranker.** LightGBM with the LambdaRank objective, 38 features (item sales and trend, customer recency and price range, customer-to-item match). Tuned with Optuna on a separate week.
3. **Explanations.** TreeSHAP contributions map to reasons such as *"Trending this week"* or *"You bought this before"*.
4. **Evaluation.** Rolling time-split validation over 4 weeks, each fold trained on the 3 prior weeks. The final week is held out and scored once. Alongside MAP@12, the notebooks report business metrics: hit rate, spend captured, coverage, long-tail share, new-item recall, and accuracy by age and history segment.

## Repository layout

```
├── notebooks/                       # run these (generated from src/)
│   ├── 01_week3_baselines.ipynb       # 6 baselines, 12-week vs. full-history window
│   ├── 02_week4_model_optimization.ipynb  # candidates + LambdaRank, Optuna, ablations, fairness, SHAP
│   └── 03_week6_testing_debugging.ipynb   # CV, bootstrap, A/B simulation, test week, error analysis
├── src/
│   ├── week3_baselines.py           # notebook sources (percent format, diff-friendly)
│   ├── week4_optimization.py
│   ├── week6_testing.py
│   └── hm_metrics.py                # MAP@12 / NDCG@12 used by the unit tests
├── tests/test_metrics.py            # unit tests for the metrics
├── tools/
│   ├── make_synthetic_hm.py         # small fake dataset with the H&M schema
│   ├── smoke_test.sh                # runs all notebooks on the synthetic data
│   └── py_to_ipynb.py               # rebuilds notebooks from src/
├── results/                         # outputs of the real Kaggle runs
│   ├── week3/                       # baseline results (screenshots of the run output)
│   ├── week4/                       # week4_results.json, charts
│   └── week6/                       # week6_results.json, charts
├── reports/                         # Week 6 report, final report, presentation script, figures
└── .github/workflows/tests.yml      # unit tests on every push; smoke test on demand
```

## Getting the data

The H&M data is not included; the competition rules do not allow redistributing it. Join the competition on Kaggle and either:

- **Run on Kaggle (recommended):** create a notebook from the competition page, so the data is attached automatically.
- **Run locally:** download `transactions_train.csv`, `customers.csv` and `articles.csv` into `data/`, or point `HM_DATA_DIR` at their folder. The notebooks search `/kaggle/input`, `data/` and the current folder.

## Running

### On Kaggle (how the reported results were produced)

1. Upload a notebook from `notebooks/` (**File → Import Notebook**) into a notebook created from the competition page.
2. Turn **Internet on**, so `implicit` and `optuna` can install. Without it, the notebooks fall back to PureSVD.
3. Choose **Save Version → Save & Run All (Commit)**, so the outputs are kept.
4. Download the results from the **Output** tab: `results_week3/`, `results_week4/` or `results_week6/`.

Kaggle run times on 4 CPUs were 41.3 minutes for Week 4 and 37.2 minutes for Week 6. Week 3 takes about 20–40 minutes.

### Locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export HM_DATA_DIR=/path/to/hm/csvs        # optional if the CSVs are in data/
jupyter notebook notebooks/
```

The full dataset ran within Kaggle's 30 GB of RAM; plan for a similar amount locally.

| Variable | Used by | Meaning |
|---|---|---|
| `HM_DATA_DIR` | all | folder with the three CSV files |
| `HM_OUT_DIR` | all | where results are written (default `results_weekN/`) |
| `HM_TRIALS` | Week 4 | number of Optuna trials (default 15) |

### Tests

```bash
pytest -q tests                 # metric unit tests (seconds)
bash tools/smoke_test.sh        # all 3 notebooks on synthetic data (about 6-15 minutes)
```

The smoke test checks that the code runs end to end. Its synthetic numbers say nothing about real performance.

## Reproducibility

- Fixed seeds (42; Week 6 also uses 7 and 2026), explicit tie-breaks in every sort, and LightGBM `deterministic=True`.
- Training negatives are sampled by a deterministic hash, not a random draw.
- Hyperparameters are frozen from the Week 4 Optuna run, which tuned on week −5 only.
- The Week 6 notebook validates the data first and stops on any failed check.
- Weeks 4 and 6 save results as they go, so a late failure loses nothing.
- The Week 6 notebook rebuilds a week from raw data and compares row hashes. It also records library versions in `week6_results.json`.
- Different library versions can round floats differently, which can move MAP@12 slightly. Pin the versions in `requirements.txt` to reproduce the reported numbers exactly.

## Reports

| File | Contents |
|---|---|
| `reports/Mutalipu_Capstone_Final_Report.docx` | Final technical report: introduction, methodology, results, discussion, future work |
| `reports/Mutalipu_Week6_Testing_Debugging_Report.docx` | Testing methodology, error analysis, reliability improvements |
| `reports/Mutalipu_Capstone_Presentation_Script.docx` | Script for the recorded stakeholder presentation |

## Future work

- **Retrieval improvements:** use full history for lapsed customers, add colour and size variants of the same product, add a seasonal trend source, and handle cold-start new products.
- **Live testing:** run a live A/B test, using hit rate as the primary metric.
- **Deployment:** build the FastAPI prototype for the Cloud Run deployment designed in Week 5.

## Acknowledgements and license

Data: H&M Group (2022), *H&M Personalized Fashion Recommendations*, Kaggle, used under the competition's terms. Code: [MIT License](LICENSE).
