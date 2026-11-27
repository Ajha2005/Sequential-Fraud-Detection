# Sequential Fault and Fraud Detection

A like-for-like study of whether transaction history improves card fraud detection, using the IEEE-CIS Fraud Detection dataset. The project compares sequence models with boosted-tree baselines and explores whether anomalous transactions can be separated into fraud and possible non-malicious faults.

**Live research site:** [sequential-fraud-detection-web.vercel.app](https://sequential-fraud-detection-web.vercel.app/)  
**Full report:** [reports/REPORT.md](reports/REPORT.md) · **Slide outline:** [reports/SLIDES.md](reports/SLIDES.md) · **Dashboard source:** [web/](web/)

## Main finding

On the real IEEE-CIS evaluation, the LSTM and Transformer did not outperform the boosted-tree models. Adding card-history features to XGBoost+ did not improve precision–recall AUC. The stronger results came from richer input features, missing-value handling, and model tuning.

Results below use the same 60,182 test transactions (2,731 fraud, about 4.5%) for each model.

| Model | ROC–AUC | PR–AUC |
|---|---:|---:|
| Logistic regression | 0.8487 | 0.3975 |
| XGBoost, original baseline | 0.8837 | 0.5376 |
| XGBoost+, no history | 0.8930 | **0.5668** |
| XGBoost+, with history | **0.8956** | 0.5580 |
| LSTM | 0.8528 | 0.4744 |
| Transformer | 0.8502 | 0.4711 |
| Blend (XGBoost+ and LSTM) | 0.8957 | 0.5604 |

The best ROC–AUC and PR–AUC come from different models. Since fraud is uncommon, PR–AUC is reported alongside ROC–AUC; the random PR–AUC baseline is about 0.045.

**Interpretation limits:** card identity is reconstructed from transaction fields because IEEE-CIS has no user ID. At least half of derived cards contain one transaction. The deep models were not fully tuned, and results come from a single run. The project’s “fault” category has no ground-truth labels in the real data, so it is exploratory.

## Fault versus fraud

A fraud classifier estimates malicious activity; an anomaly detector identifies unusual feature patterns. Their combination can flag transactions for review, but the real dataset cannot confirm that an anomaly is a benign fault. In the held-out validation and test rows, 11,687 transactions fell in the anomaly / low-fraud-score quadrant. Of those, 96.5% had at least one feature more than five standard deviations from the mean. This is evidence of extreme features, not proof of benign intent.

See the [report’s fault analysis](reports/REPORT.md) for the quadrant results, sampling method, and limitations.

## How the pipeline works

~~~text
Kaggle CSVs or synthetic fallback
            ↓
merge and standardize transactions
            ↓
causal feature engineering and card-level sequences
            ↓
tabular baselines + LSTM + Transformer + anomaly model
            ↓
common-row evaluation, threshold analysis, and plots
~~~

The pipeline is organized into phases under `scripts/`:

- Data retrieval, merging, and exploratory analysis
- Feature engineering and sequence construction
- Logistic regression and XGBoost baselines
- XGBoost+ history ablation and sequence-model training
- Fault/fraud analysis and common-row evaluation
- Visualizations and reports

Core code lives in `src/sfraud/`; configuration is centralized in `configs/config.yaml`. Read [reports/REPORT.md](reports/REPORT.md) for the detailed methodology, version history, metrics, and caveats.

## Repository layout

~~~text
configs/config.yaml       Shared paths and model settings
src/sfraud/data/          Data retrieval, merging, synthetic data, sequences
src/sfraud/features/      Causal transaction and history features
src/sfraud/models/        Baseline, LSTM, Transformer, and autoencoder models
src/sfraud/training/      Training loops and model entry points
src/sfraud/evaluation/    Metrics, comparisons, thresholds, and fault analysis
src/sfraud/visualization/ Plots and visual style
scripts/                  Phase-by-phase CLI and full pipeline runner
tests/                    Unit tests
reports/                  Report, metrics, figures, and review samples
web/                      Static research site and benchmark dashboard
~~~

## Setup

Python 3.10+ is recommended. Create an environment and install the project:

~~~bash
python3 -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell
.venv\\Scripts\\Activate.ps1

pip install -r requirements.txt
pip install -e .
~~~

For development and tests:

~~~bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v
~~~

## Run the pipeline

Run the complete workflow:

~~~bash
bash scripts/run_pipeline.sh
~~~

Or run phases individually:

~~~bash
python scripts/phase0_get_data.py
python scripts/phase1_eda.py
python scripts/phase2_build_sequences.py
python scripts/phase3_train_baseline.py
python scripts/phase3b_train_xgb_plus.py
python scripts/phase4_train_deep_models.py
python scripts/phase5_fault_fraud.py
python scripts/phase6_evaluate.py
python scripts/phase6b_blend_thresholds.py
python scripts/phase7_visualize.py
~~~

Every phase reads `configs/config.yaml`. When real Kaggle files are not present, the pipeline can use the synthetic generator for development and tests. Synthetic metrics are not evidence about real-world fraud performance.

### Real IEEE-CIS data

The dataset is hosted by the [Kaggle IEEE-CIS Fraud Detection competition](https://www.kaggle.com/c/ieee-fraud-detection). To download it:

1. Accept the competition rules on Kaggle.
2. Configure Kaggle API credentials locally.
3. Run `python scripts/phase0_get_data.py`.

The source CSVs are not included in this repository.

## Dashboard

The static site in `web/` presents the cohort, model comparisons, operating points, and fault/fraud caveats. It is deployed on Vercel and updates from the repository’s `main` branch.

To preview it locally from the repository root:

~~~bash
python -m http.server 8000 --directory web
~~~

Open [http://localhost:8000](http://localhost:8000).

## Reproducibility and evaluation

- The real-data results are from code version v5 (commit `0b13e61`) and the IEEE-CIS dataset.
- Cards, rather than individual rows, are split into chronological train, validation, and test groups.
- Thresholds are selected on validation data and evaluated unchanged on test data.
- Sequence models process each card’s first 30 transactions.
- The blend and threshold analysis evaluates models on common test rows.

See [reports/REPORT.md](reports/REPORT.md) for the complete operating-point table, bootstrap intervals, model details, and limitations.
