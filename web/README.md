# Signal dashboard

A dependency-free, responsive frontend for the Sequential Fraud Detection research project. It presents the reported real-data benchmark results and the fault/fraud analysis with the limitations kept visible.

## Run locally

From the repository root, start any static file server. For example:

```bash
python -m http.server 8000 --directory web
```

Then open `http://localhost:8000`.

## Data notes

The benchmark metrics and cohort counts shown here are transcribed from the real IEEE-CIS run described in [`../reports/REPORT.md`](../reports/REPORT.md) and the repository README. “Fault” is exploratory; the real dataset contains no fault ground-truth labels.

