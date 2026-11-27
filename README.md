# Sequential Fault and Fraud Detection

<p align="center">
  <strong>Does a transaction make more sense in sequence?</strong><br>
  A like-for-like study of transaction history, fraud detection, and anomaly review on IEEE-CIS.
</p>

<p align="center">
  <a href="https://sequential-fraud-detection-web.vercel.app/">Live research site</a>
  · <a href="reports/Sequential_Fault_Fraud_Detection_Project_Report_Final.docx">Final report (Word)</a>
  · <a href="reports/REPORT.md">Technical report (Markdown)</a>
</p>

---

## At a glance

| Dataset | Test cohort | Fraud prevalence | Models |
|---|---:|---:|---|
| IEEE-CIS Fraud Detection | 60,182 transactions | 2,731 fraud · 4.5% | Logistic regression, XGBoost, LSTM, Transformer, blend |

**Finding:** sequence models did not outperform the boosted-tree baselines on this real-data evaluation. Adding card-history features to XGBoost+ did not improve PR–AUC. The gain over the original XGBoost came from richer features, missing-value handling, and tuning.

## Results

All models are evaluated on the same 60,182 test transactions. Higher is better.

| Model | ROC–AUC | PR–AUC |
|---|---:|---:|
| Logistic regression | 0.8487 | 0.3975 |
| XGBoost · original | 0.8837 | 0.5376 |
| XGBoost+ · no history | 0.8930 | **0.5668** |
| XGBoost+ · with history | 0.8956 | 0.5580 |
| LSTM | 0.8528 | 0.4744 |
| Transformer | 0.8502 | 0.4711 |
| Blend · XGBoost+ / LSTM | **0.8957** | 0.5604 |

The Blend has the highest ROC–AUC; XGBoost+ without history has the highest PR–AUC. The top ROC–AUC scores differ by 0.0001. The random PR–AUC baseline is approximately 0.045.

![Model benchmark comparison](reports/figures/plot5_benchmark_comparison.png)

<details>
<summary><strong>What the operating points mean</strong></summary>

Thresholds were chosen on validation data and then applied unchanged to test data.

| XGBoost+ operating point | Precision | Recall | F1 | Reading |
|---|---:|---:|---:|---|
| F1-optimal | 0.575 | 0.502 | 0.536 | Catches about half of fraud |
| ~70% recall target | 0.284 | 0.695 | 0.403 | Higher recall, lower precision |

</details>

## How the system is organized

~~~mermaid
flowchart LR
    A["IEEE-CIS CSVs"] --> C["Merge and standardize"]
    B["Synthetic fallback"] --> C
    C --> D["Causal feature engineering"]
    D --> E["Card-level sequences"]
    D --> F["Flat transaction features"]
    E --> G["LSTM"]
    E --> H["Transformer"]
    F --> I["Logistic regression"]
    F --> J["XGBoost / XGBoost+"]
    C --> K["Autoencoder anomaly score"]
    G --> L["Common-row evaluation"]
    H --> L
    I --> L
    J --> L
    K --> M["Fault/fraud review"]
    L --> N["Metrics, thresholds, plots"]
    M --> N
~~~

### Evaluation design

~~~mermaid
flowchart LR
    A["Transactions grouped by derived card"] --> B["Order cards by first transaction time"]
    B --> C["Train · 70%"]
    B --> D["Validation · 15%"]
    B --> E["Test · 15%"]
    D --> F["Choose models, blend, and thresholds"]
    C --> G["Fit models"]
    G --> H["Score common test rows"]
    F --> H
    H --> I["ROC–AUC · PR–AUC · operating points"]
~~~

Cards stay within one split; the training set broadly precedes validation and test in time. Threshold selection uses validation data, not test data.

## Reading the findings

- **History:** XGBoost+ without history reaches PR–AUC 0.5668; with history it reaches 0.5580.
- **Features:** XGBoost+ without history improves on the original XGBoost by 0.0292 PR–AUC in the same-row comparison shown above. This result reflects richer features and tuning, not card history.
- **Sequence models:** LSTM and Transformer scores are below the boosted-tree results in this evaluation.
- **Fault vs fraud:** 11,687 held-out rows fall in the anomaly / low-fraud-score quadrant. Of these, 96.5% have a feature more than five standard deviations from the mean. This indicates extreme feature values; it does not establish that a row is a benign fault.

## Important limits

- IEEE-CIS has no explicit user identifier. The project reconstructs approximate cards from transaction fields; at least half of the 161,453 derived cards contain one transaction.
- The LSTM and Transformer were not fully tuned, and results come from a single run.
- The real dataset has no ground-truth “fault” label. Fault/fraud separation is exploratory and needs verified labels.
- Synthetic data supports development and testing only; its metrics are not evidence about real fraud detection.

See the [full report](reports/REPORT.md) for the version history, methodology, complete threshold table, bootstrap intervals, and fault-quadrant review.

## Run it locally

### 1. Set up the environment

~~~bash
python3 -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e .
~~~

For development and tests:

~~~bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v
~~~

### 2. Provide data

The real dataset is available from the [Kaggle IEEE-CIS competition](https://www.kaggle.com/c/ieee-fraud-detection). Accept its rules, configure Kaggle credentials locally, then run the data step. Source CSVs are not stored in this repository.

When the CSVs are absent, the pipeline can use the synthetic fallback.

### 3. Run the pipeline

~~~bash
bash scripts/run_pipeline.sh
~~~

Or run the phases individually:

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

All scripts read settings from `configs/config.yaml`.

## Project map

~~~text
configs/config.yaml       Shared paths, data split, and model settings
src/sfraud/data/          Download, merge, EDA, synthetic data, sequences
src/sfraud/features/      Causal transaction and history features
src/sfraud/models/        Baseline, LSTM, Transformer, autoencoder
src/sfraud/training/      Training engine and model entry points
src/sfraud/evaluation/    Metrics, comparisons, thresholds, fault analysis
src/sfraud/visualization/ Plots and shared styles
scripts/                  Phase-by-phase CLI and full pipeline runner
tests/                    Unit tests
reports/                  Report, figures, metrics, and review samples
web/                      Static research site
~~~

The live site is built from `web/`. Preview it locally from the repository root:

~~~bash
python -m http.server 8000 --directory web
~~~

Then open [localhost:8000](http://localhost:8000).
