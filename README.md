# Network Intrusion Detection System (NIDS)

[![CI](https://github.com/justcode69-dev/Network-Intrusion-Detection-System/actions/workflows/ci.yml/badge.svg)](https://github.com/justcode69-dev/Network-Intrusion-Detection-System/actions/workflows/ci.yml)

Classifies network flows as benign or as a specific attack (DDoS, port scan, brute force, ...)
using the CIC-IDS2017 dataset. Includes a leakage-safe data pipeline, four model families compared
with MLflow, SHAP error analysis, a prediction API, a drift check and a dashboard.

![Dashboard: results of the best model](docs/dashboard.png)

**Main results** of the best model (XGBoost) on 86,730 test flows. Each class is split in
time order, so the model is tested on later traffic than it was trained on:

- Finds 98.4% of attacks with a false alarm rate of 0.05% (30 of 57,819 benign flows).
- Macro-F1 over 14 classes is 0.829.
- Misses the botnet completely (0 of 392 flows), because it changed its behaviour. The drift check
  flags its port without needing labels.

These numbers hold for this dataset only. See [Limits](#limits) before comparing them with others.

## Setup (Ubuntu 24.04 / WSL, Python 3.12)

```bash
python3 -m venv ~/venvs/nids && source ~/venvs/nids/bin/activate
pip install -r requirements-dev.txt
pip install -e .
```

Optional: copy `.env.example` to `.env` to keep the data outside the repository.

## Usage

```bash
python -m nids.download   # 284 MB zip, SHA-256 verified
python -m nids.subset     # writes data/interim/subset.parquet
python -m nids.prepare    # writes data/processed/{train,val,test}.parquet and reports/eda.md
python -m nids.train_baselines   # trains the baselines, writes reports/results.md
python -m nids.train_xgboost     # four imbalance variants, about 4 to 6 minutes on 16 threads
python -m nids.train_mlp         # three PyTorch variants on CPU, about 3 minutes
python -m nids.explain           # SHAP, error analysis and port ablation
python -m nids.drift             # compares the test set with the training set
python -m nids.sample            # writes examples/sample_flows.csv for the dashboard
streamlit run streamlit_app.py --server.address 127.0.0.1   # http://localhost:8501
pytest -q
```

## Data

Source: [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) by the Canadian Institute
for Cybersecurity, `GeneratedLabelledFlows` version, downloaded from a pinned Hugging Face mirror.

The subset caps BENIGN at 300,000 rows and every other class at 50,000 (seed 42). Smaller
classes are kept whole: 2,830,743 labelled flows become 489,616. Counts per class are in
[reports/subset_summary.csv](reports/subset_summary.csv).

Because large classes are capped, class proportions in the subset differ from the full dataset.
Precision measured on the subset does not carry over directly to real traffic.

### Cleaning

Rows with NaN, infinite or impossible negative values are removed, and so are exact duplicates.
450,882 rows and 66 features remain. IP addresses, source port and timestamp are kept for
analysis but are not model inputs.

Heartbleed is excluded: its 11 rows come from one connection, so it cannot be in both train and
test without leakage. That leaves 14 classes.

### Split

| Split | Rows |
|---|---:|
| train | 271,737 |
| val | 92,415 |
| test | 86,730 |

Each class is split in time order (about 60/20/20), because every attack ran on a single day and
a split by day would leave whole classes out of training. Flows of one connection stay together:
the same 5-tuple with gaps of at most 5 minutes counts as one session.

Limits to keep in mind:

- The test set has only 5 SQL injection and 18 Infiltration rows, so recall on them is a rough
  indication. Neither class has validation rows.
- Train and test attacks come from the same campaigns, so the results do not show how well a
  model detects attacks it has never seen.
- Connections that span a cut stay whole, so the time windows of some DoS classes overlap by a
  few minutes.

Full tables: [reports/eda.md](reports/eda.md).

## Results

Best variant of each model, chosen on validation macro-F1. No hyperparameters were tuned.

| Model | Val macro-F1 | Test macro-F1 | Test macro-F1 (classes with 100+ rows) | Attack recall | False alarm rate |
|---|---:|---:|---:|---:|---:|
| **XGBoost, balanced class weights** | 0.907 | 0.829 | 0.826 | 0.984 | 0.0005 |
| Random Forest | 0.896 | 0.737 | 0.823 | 0.974 | 0.0004 |
| PyTorch MLP, no class weights | 0.879 | 0.684 | 0.798 | 0.983 | 0.0026 |
| Logistic Regression | 0.849 | 0.677 | 0.789 | 0.970 | 0.0027 |
| Always BENIGN | 0.064 | 0.057 | 0.067 | 0.000 | 0.0000 |

*Attack recall* counts an attack as caught even if the predicted attack type is wrong. Always
predicting BENIGN gives 66.7% accuracy, so accuracy is not used to compare models.

What the numbers do and do not show:

- **XGBoost beats the MLP, mainly on false alarms.** Both catch about 98% of attacks, but the MLP
  raises about five times as many false alarms. Over four random seeds the MLP reached 0.879 to
  0.884 on validation, so the gap to XGBoost is not down to one unlucky run.
- **Imbalance handling did not help clearly.** Class weights and SMOTE moved XGBoost by at most
  0.004 on validation. For the MLP they lowered the score: full balancing dropped it to 0.794 and
  raised the false alarm rate to 4%.
- **Part of the test macro-F1 gap rests on very few rows.** SQL injection and Infiltration have 23
  test rows together. The column for classes with 100+ rows leaves them out.
- **Every model misses all Bot flows in the test set (0 of 392).** The botnet behaves differently
  in the test period: the typical flow there has three packets each way and the client sends no
  data, while the typical training flow exchanges data. The split by time exposes this change.
- **XSS and web brute force are often confused with each other.**

All variants and per-class tables: [reports/results.md](reports/results.md).

## Error analysis

SHAP values of the best model, its most frequent mistakes and an ablation are in
[reports/error_analysis.md](reports/error_analysis.md). Main findings:

- **The destination port is the most used feature, partly as a shortcut.** It makes up 89% of the
  SHAP total for FTP brute force and 81% for SSH. Trained without it, the model still finds 99% of
  FTP and 92% of SSH attacks, and overall attack recall falls only from 0.984 to 0.981.
- **Infiltration detection rests on the port.** Without it, recall drops from 18 of 18 to 4 of 18,
  so the perfect score should not be trusted.
- **Bot is missed because its traffic changed.** In training the typical Bot flow has an average
  packet size of 39 bytes and lasts 59 ms. In the test period it is 3 bytes and about 1 second.
- **Web attacks are recognised, but not their type.** 37% of brute force flows are labelled XSS and
  58% of XSS flows are labelled brute force.

### Experiment tracking

Every training run logs its parameters, metrics, model and confusion matrix to MLflow:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000
```

## Dashboard

```bash
streamlit run streamlit_app.py --server.address 127.0.0.1      # http://localhost:8501
```

- **Model results:** recall per class, confusion matrix and a comparison of all models.
- **Detect attacks:** classifies sample flows or an uploaded CSV, and shows with SHAP values which
  features led to a prediction.
- **Traffic drift:** the drift check per port.

Only *Detect attacks* needs a trained model. The other pages read the files in `reports/`. The
sample has up to 20 flows per class, so it is not a realistic traffic mix.

## Prediction API

```bash
uvicorn nids.api:app --port 8000      # docs at http://localhost:8000/docs
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d @examples/request.json
```

`POST /predict` takes 1 to 1,000 flows with all 66 features and returns a label, `is_attack` and a
confidence for each. Missing, unknown, non-finite or impossible values are rejected with status
422. `GET /health` reports the loaded model.

The confidence is the model's own score. It is not calibrated, so 0.9 does not mean "right 90% of
the time". The API has no authentication: do not expose it to the internet as it is.

### Docker

The image holds the code and the CPU-only serving dependencies. The trained model is mounted, so a
new model does not need a new image. Train it first (see Usage).

```bash
docker build -t nids .
docker run --rm -p 8000:8000 -v "$(pwd)/models:/app/models:ro" nids
```

## Drift check

```bash
python -m nids.drift --current new_flows.parquet --fail-on-drift
```

Compares new flows (Parquet or CSV) with the training data using the KS statistic of each feature,
for all traffic and for each destination port. It needs no labels, and `--fail-on-drift` lets a
scheduled job raise an alarm.

On the test set ([reports/drift.md](reports/drift.md)) the overall check finds nothing, because Bot
is only 0.5% of the flows. The per-port check flags port 8080, where the missed Bot flows are: 66%
of its features have drifted. It also flags port 123 (NTP), which has almost only benign traffic, so
a flag means "look here", not "attack". The thresholds were set after looking at this data, so this
is a demonstration and not an independent test.

## Limits

- The data is from 2017, from one lab network with scripted attacks. The scores say nothing certain
  about other networks, and there was no test on live traffic.
- The input is flow features, not packets. A tool that computes the same 66 features, such as
  CICFlowMeter, has to run before the model.
- The test set has a third of attacks, far more than real traffic. With fewer attacks, a larger part
  of the alerts would be false at the same false alarm rate.
- The model cannot name attack types it was not trained on, and a known attack that changes its
  behaviour can be missed, as Bot shows.
- Neither the API nor the dashboard has a login.

## Project layout

```text
src/nids/          pipeline, models, evaluation, API, drift check
app_pages/         dashboard pages (entry point: streamlit_app.py)
configs/           all settings
reports/           generated tables and metrics
tests/             pytest suite, also run by GitHub Actions
examples/          example API request and sample flows
```
