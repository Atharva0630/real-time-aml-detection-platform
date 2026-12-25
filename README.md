# Real-Time AML Detection Platform

[![Tests](https://github.com/Atharva0630/real-time-aml-detection-platform/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Atharva0630/real-time-aml-detection-platform/actions/workflows/tests.yml)

**Team project** by Fayyaz Khan, Atharva Bhardwaj and Divyanshu Ranjan.

Explainable anti-money-laundering (AML) detection on IBM's synthetic AML transactions dataset (HI-Small, 5.08 million transactions). The pipeline ingests and validates raw transactions, builds leakage-safe behavioural features, scores every transaction with a tuned XGBoost model, explains each alert with SHAP reason codes, turns scores into a 0-100 risk score with High/Medium/Low tiers, and serves the alerts in a Streamlit investigation dashboard with case management.

> **Status (December 2026): complete.** The batch pipeline, risk scoring and dashboard work end to end on HI-Small. The same model also scores payments live from Kafka and raises the same alerts. An AI investigation assistant is experimental. Airflow rebuilds the batch pipeline from the raw CSV in Docker and checks every stage. The dashboard also runs in Docker. A FastAPI web API scores single payments and serves the alerts. Payment data from other banks can be imported, cleaned and prepared for training. Ideas for later are under [Possible future work](#possible-future-work).
>
> This is an educational prototype on synthetic data, not a certified AML compliance system.

## Results

Test period: 9-10 September 2022, **862,792 transactions, 956 laundering (0.11%)**. Thresholds and tier cut-offs were chosen on the validation period. The test period only reports results and never chooses a setting. It was scored before and after the pattern features were added, and once for the [tuning comparison](#tuning-xgboost-with-optuna), after which the winning model was published. All these results are shown below.

| Model | Features | PR-AUC | ROC-AUC | Recall in top 1% of scores |
|---|---|---:|---:|---:|
| **XGBoost, tuned** | all | **0.514** | 0.984 | **74.9%** |
| XGBoost, tuned | without `payment_format` | 0.301 | 0.939 | 44.5% |
| Logistic Regression | all | 0.043 | 0.976 | 43.1% |
| Logistic Regression | without `payment_format` | 0.022 | 0.958 | 25.4% |

A random model scores a PR-AUC equal to the laundering rate (about 0.001), so XGBoost's 0.514 is roughly 460 times better than chance.

**Risk tiers on the test period** (cut-offs set by review capacity on validation):

| Tier | Transactions | Precision | Laundering caught | Cumulative recall |
|---|---:|---:|---:|---:|
| High (top 0.1%) | 978 (0.11%) | 50.6% | 495 | 51.8% |
| Medium (next 0.9%) | 9,329 (1.08%) | 2.6% | 240 | 76.9% |
| Low | 852,485 (98.81%) | 0.03% | 221 | 100% |

About one in two High alerts is laundering.

**Findings**

- **Payment format is a shortcut in this dataset.** ACH carries 834 of the 956 laundering cases in the test period (87%), and `payment_format` is the largest SHAP driver. Without it, XGBoost still reaches PR-AUC 0.301 from behavioural features alone. That number is unstable: the settings were tuned with `payment_format`, and the same training in Docker gives 0.422.
- **Known gap:** at the validation-chosen threshold, XGBoost catches **0 of the 122 non-ACH laundering cases**. Graph features were the planned fix, but the training and validation data suggest they would not help:
  - About 91% of non-ACH laundering is payments sent by 15 very large hub accounts, out of about 416,000 accounts (more than 5,000 outgoing payments each in 8 days). Only about 0.14% of those hubs' payments are laundering.
  - Within the hubs, none of 14 signals separates laundering from ordinary payments, including amount, timing, repeat payments and how connected the receiver is within two hops. Every AUC was between 0.45 and 0.53, where 0.5 is a coin toss. Each signal was tested on its own, so a combination could still hold something.
- Pattern features (fan-in, fan-out, pass-through, cycles) raised PR-AUC from 0.373 to 0.400 and top-1% recall from 71.2% to 74.7%, before the tuning. Each number comes from one training run; see the next point.
- **One training run can mislead.** With the settings used before the tuning, five random seeds gave a test PR-AUC anywhere from 0.375 to 0.437, so the 0.027 gain from pattern features can be luck. The tuned settings are much steadier: 0.514 to 0.517 over five seeds, and 0.515 when rebuilt in Docker on Linux ([Orchestration with Airflow](#orchestration-with-airflow)).
- **Tuning helped most at the top of the list.** Mean test PR-AUC rose from 0.407 to 0.515 over five seeds, and every tuned run beats every earlier one ([details](#tuning-xgboost-with-optuna)). In the published alerts, the High tier now catches 495 laundering payments instead of 405.
- **Anomaly detection does not help here.** An Isolation Forest trained without labels ranks laundering above ordinary payments overall (ROC-AUC 0.77 to 0.79), but its most unusual payments are not the laundering ones: in the top 1% it catches 7 to 10 cases, where a random pick would catch about 10 and XGBoost catches 716. It is not used in the risk score ([details](#anomaly-detection-isolation-forest)).
- The most common top reasons among the 807 payments above the threshold are "first payment between these two accounts" (339), a long time since the sender's previous payment (140) and "receiver had been paid by several different accounts before" (126).
- Probabilities are calibrated on validation with isotonic regression. In the top bin (above 60%) the model predicted 89.8% laundering against 87.4% actual on the test period. The 130 highest alerts show an estimated probability of 100%, because every validation payment with such a score was laundering. All 130 were laundering on the test days too, but read it as "very high", not as certain.

Analysis of the model before the tuning: [`notebooks/04_baseline_results.ipynb`](notebooks/04_baseline_results.ipynb).

### Tuning XGBoost with Optuna

Optuna tried 40 combinations of settings, and MLflow recorded every run. Each step used only data that no later step depended on:

1. **Search, training days only.** Each trial was fitted on 1-4 September and scored on 5-6 September. The settings used until then were trial 0 (PR-AUC 0.351); the best trial reached 0.467.
2. **Decision, on validation.** The earlier and the best settings were each trained with five random seeds. The rule was fixed beforehand: adopt the tuned settings only if their worst run beats the best run of the earlier settings.
3. **Test, once.** The same ten models were scored on the test days after the decision was committed.

| Mean of five seeds (lowest to highest) | Earlier settings | Tuned settings |
|---|---:|---:|
| Validation PR-AUC | 0.431 (0.412 to 0.462) | **0.550** (0.546 to 0.554) |
| Test PR-AUC | 0.407 (0.375 to 0.437) | **0.515** (0.514 to 0.517) |
| Test recall in the top 0.1% | 42.0% (41.3% to 43.2%) | **50.0%** (49.8% to 50.3%) |
| Test recall in the top 1% | 73.0% (70.9% to 74.7%) | **75.0%** (74.9% to 75.2%) |

- **The gain is at the top of the list.** With a small review capacity (0.1% of payments) the tuned model catches about 8 percentage points more laundering. In the top 1% the gain is only about 2 points.
- **Results depend much less on luck.** The test PR-AUC varies by 0.003 between seeds instead of 0.062.
- **Much less extra weight for laundering.** The earlier settings counted each laundering payment about 1,283 times, the tuned ones count it about 3 times. Several settings changed together, so the gain cannot be credited to this one alone.
- **The tuned settings are now the published model.** `train_baselines.py` uses them, and training it again gives the compared model to the last digit (seed 42: 0.5139).
- **The non-ACH gap remains.** The tuned models find 1 of the 122 non-ACH cases in the top 1%.

Results: [`outputs/metrics/`](outputs/metrics) (`hi_small_tuning_*`). To repeat it (about an hour and a half on the laptop):

```bash
pip install -r requirements.txt -r requirements-tuning.txt
python -m src.models.supervised.tune_xgboost search --trials 40
python -m src.models.supervised.tune_xgboost compare
python -m src.models.supervised.tune_xgboost test
mlflow ui --backend-store-uri sqlite:///outputs/models/tuning/mlflow.db
```

The steps refuse to run again while the result files exist, so that the test days are not used twice by accident.

### Anomaly detection: Isolation Forest

XGBoost learns from past laundering labels. An Isolation Forest does not: it only scores how unusual a payment is, so it might have caught what XGBoost misses. It was trained on the training period without labels, with settings chosen on validation. Test period, three random seeds:

| Model | PR-AUC | ROC-AUC | Laundering in the top 1% (8,628 payments) |
|---|---:|---:|---:|
| Isolation Forest, all features | 0.0022 to 0.0024 | 0.77 to 0.79 | 7 to 10 of 956 |
| Isolation Forest, without `payment_format` | 0.0022 | 0.76 to 0.77 | 7 to 8 of 956 |
| Random pick | 0.0011 | 0.5 | about 10 of 956 |
| XGBoost, all features | 0.514 | 0.984 | 716 of 956 |

- **Unusual is not the same as laundering.** In this dataset the most unusual payments are almost all ordinary ones.
- **It does not close the non-ACH gap.** With 8,628 alerts it finds 4 of the 122 non-ACH cases (2 without `payment_format`), where a random pick would find about 1. XGBoost finds 1 with the same number of alerts. That is too few to be useful.
- **Blending did not help.** Averaging the two models' percentile ranks lowered validation PR-AUC at every weight tried, from 0.546 to 0.128 at a forest weight of 5%. Averaging ranks is only one way to combine models, and it is sensitive at the very top of the list.
- **Decision:** the risk score stays on XGBoost alone. Only an Isolation Forest was tested, so other anomaly detectors could behave differently.

### AI investigation assistant: evaluation

It was tested three times, on 20 High-tier test alerts each: twice on the alerts of the model before the tuning, and once on the current ones.

**First evaluation.** The first version also recommended escalate, monitor or close. The sample had 10 laundering alerts and 10 others. The assistant never sees the labels.

| Measure | Result |
|---|---:|
| Laundering alerts it recommended escalating | 3 of 10 |
| Non-laundering alerts it recommended escalating | 2 of 10 |
| Reports where every transaction ID and amount matches the data | 20 of 20 |
| Reports with no unsupported or contradictory claim | 10 of 20 |
| Average time per alert (Qwen3 4B, RTX 3050 4 GB) | 50 s |

3 against 2 is no better than chance on this sample. All 20 recommendations also match a fixed rule: escalate if the tools found a money loop or a strong pass-through, otherwise monitor. That rule needs no language model, so it was run on all 978 current High-tier alerts:

| Signal | Alerts flagged | Laundering if flagged | Laundering if not flagged | Same number picked by risk score |
|---|---:|---:|---:|---:|
| Money loop | 217 | 23.5% | 58.3% | 94.5% |
| Strong pass-through | 227 | 65.6% | 46.1% | 93.8% |
| Either (the assistant's rule) | 387 | 44.4% | 54.7% | 85.8% |

- **The risk score is the better guide.** For the same number of alerts it finds more laundering than either signal.
- **A money loop is a real warning sign, but the score already counts it.** On validation, 7.7% of laundering transactions have one against 0.1% of normal ones. Inside the High tier it is not extra evidence: alerts with a loop are laundering less often than the others, and an earlier payment back to the sender is already a top-3 reason for 137 of the 978 alerts.
- **A strong pass-through stands out only inside this tier.** Among validation ACH payments it is no more common in laundering (24.5%) than in normal payments (27.8%).
- **What changed:** the assistant no longer recommends an action. The risk score ranks alerts, the assistant summarises evidence, and the analyst decides.
- The usual unsupported claim was calling activity "normal" when no tool measured that.
- The test-period figures were not used to change any model or threshold.

**Second and third evaluation.** The version without recommendations was tested on 20 other alerts, and again on 20 alerts of the tuned model:

| Measure | First | Second | Third (tuned model) |
|---|---:|---:|---:|
| Every transaction ID and amount matches the data | 20 of 20 | 20 of 20 | 19 of 20 |
| Passes the automatic consistency check | 10 of 20 | 20 of 20 | 20 of 20 |
| No wrong or unsupported statement found when read in full | not done | 14 of 20 | 10 of 20 |
| Average time per alert | 50 s | | 53 s |

- **The assistant did not get better,** and 20 reports are too few to say that it got worse. In the third evaluation the reports were compared with their own check results, not with every transaction, so more mistakes are possible.
- **The automatic check misses mistakes.** The typical one is a wrong label, such as "fan-out" for several payments to one account. One report said that the sender received $14,187.74 in the last 24 hours and also that it received nothing.
- **It is good at quoting data, not at judging it.** It stays experimental, and its reports need checking against the transactions.

## How it works

```mermaid
flowchart LR
    A[IBM AML CSV<br/>HI-Small] --> B[Ingestion and validation<br/>CSV to Parquet + quarantine]
    B --> C[Features<br/>leakage-safe, chronological split]
    C --> D[Models<br/>Logistic Regression, XGBoost]
    D --> E[Explanations<br/>SHAP reason codes]
    E --> F[Risk score and alerts<br/>0-100 score, tiers]
    F --> G[Streamlit dashboard<br/>alert queue, investigation, cases]
    G -.-> H[AI investigation assistant<br/>experimental, local LLM]
```

| Stage | Module | What it does | Output |
|---|---|---|---|
| 1. Ingest | `src/ingestion/csv_to_parquet.py` | Reads the raw CSV in chunks, applies a fixed schema, builds bank-qualified account IDs, assigns stable transaction IDs, sends invalid rows to quarantine with a reason | `data/processed/`, `data/quarantine/` |
| 2. Features | `src/features/build_features.py` | Builds transaction, sender and receiver history features from strictly earlier transactions only; splits train/validation/test by time | `data/features/` |
| 3. Train | `src/models/supervised/train_baselines.py` | Trains Logistic Regression and XGBoost (tuned settings) with and without `payment_format`; picks thresholds on validation; evaluates alert budgets | `outputs/models/`, `outputs/metrics/` |
| 4. Explain | `src/explain/reason_codes.py` | Exact TreeSHAP values from XGBoost turned into plain-English reasons per alert | `outputs/reports/`, `outputs/figures/` |
| 5. Score | `src/scoring/risk_scoring.py` | 0-100 risk score, High/Medium/Low tiers, calibrated probability, alerts table | `outputs/alerts/`, `outputs/metrics/` |
| 6. Dashboard | `app/dashboard.py` | Overview, alert queue, investigation view, model performance, case management | `outputs/cases/` (SQLite, git-ignored) |
| 7. API | `src/api/` | Scores one payment per request with the live features and the same model; lists and filters the alerts | JSON |
| Other data | `src/ingestion/import_data.py` | Imports another bank's CSV: matches the columns, checks every row, builds the same features, splits by date | `data/processed/<name>`, `data/features/<name>`, `data/quarantine/<name>` |
| Experiment | `src/models/supervised/tune_xgboost.py` | Optuna search, five-seed comparison and one test run, tracked in MLflow; changes no alert or score | `outputs/metrics/` |
| Experiment | `src/models/unsupervised/isolation_forest.py` | Isolation Forest compared with XGBoost; changes no alert or score | `outputs/metrics/` |
| Experimental | `src/agent/` | Local LLM (Ollama) that calls investigation tools, writes a case report and fact-checks every ID and amount | `outputs/agent/` (git-ignored) |

### Design decisions

- **No data leakage.** Every feature uses only transactions with a strictly earlier timestamp and never the label. Exchange rates are estimated from the training period only. Thresholds, tier cut-offs and calibration are fitted on validation.
- **Chronological split.** Train 1-6 Sep (3,248,921 transactions, 2,530 laundering), validation 7-8 Sep (965,524 / 1,036), test 9-10 Sep (862,792 / 956). The 11-18 Sep tail only holds the ends of laundering patterns, so it is excluded. The decision is documented in [`notebooks/03_data_validation.ipynb`](notebooks/03_data_validation.ipynb).
- **Nothing is dropped silently.** Rows that fail validation go to a quarantine folder with a reason. All 5,078,345 HI-Small rows passed.
- **Account IDs are bank-qualified**, because account codes are only unique within a bank.
- **Ablation without `payment_format`** measures how much the models lean on the ACH shortcut.
- **Alert budgets, not just F1.** Models are compared on how much laundering they catch in the top 0.1%, 0.5% and 1% of scores, which is how an investigation team's capacity works.
- **Humans decide.** Risk scores and AI reports are signals for review; the AI assistant never sees labels.

## Dashboard

Run `streamlit run app/dashboard.py` (or double-click `run_dashboard.bat` on Windows). It opens straight after cloning, using the alert and metric files already in `outputs/`; the account-level views need the feature files from pipeline step 2. It can also run in a container: see [Dashboard in Docker](#dashboard-in-docker).

- **Overview:** transactions scored, alert counts by tier, open cases, alerts over time, alerts by payment format and the most common reasons.
- **Live monitor:** payments scored from Kafka as they arrive, with speed, delay and the newest alerts.
- **Alert queue:** highest risk first, filtered by tier, case status, payment format, minimum risk score, date range and account ID.
- **Investigation:** per alert, tabs for *Why flagged* (SHAP reasons), *Account network*, *Sender timeline*, *AI investigation* and *Case*.
- **Case management:** status (New, In review, Escalated, Closed - false positive, Closed - reported), assignee and notes, stored in SQLite.
- **Import data:** upload another bank's CSV, match its columns and get a quality report ([details](#import-other-payment-data)).
- **Model performance:** laundering caught against review budget, calibration and global SHAP importance.

![Overview: alert counts, alerts over time, payment formats and top reasons](docs/overview.png)

![Investigation: why one alert was flagged](docs/investigation.png)

![Live monitor: payments scored from Kafka as they arrive](docs/live_monitor.png)

## Getting started

### Prerequisites

- Python 3.12 or newer (developed and tested on Python 3.15, Windows)
- Git
- The IBM AML dataset: download `HI-Small_Trans.csv` from [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
- Optional, for the AI assistant only: [Ollama](https://ollama.com) with `ollama pull qwen3:4b-instruct-2507-q4_K_M` (the non-thinking build of Qwen3 4B; the original `qwen3:4b` reasons in plain text before every tool call and is several times slower)

### Setup

```bash
git clone https://github.com/Atharva0630/real-time-aml-detection-platform.git
cd real-time-aml-detection-platform
python -m venv venv
```

Activate the environment:

```bash
# Windows (Command Prompt)
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

Install dependencies and place the data:

```bash
pip install -r requirements.txt
```

Put `HI-Small_Trans.csv` in `data/raw/ibm_aml/`.

### Run the pipeline

Run each stage from the project root, in order:

```bash
python -m src.ingestion.csv_to_parquet --dataset HI-Small
python -m src.features.build_features --dataset HI-Small
python -m src.models.supervised.train_baselines --dataset HI-Small
python -m src.explain.reason_codes --dataset HI-Small
python -m src.scoring.risk_scoring --dataset HI-Small
streamlit run app/dashboard.py
```

Optional anomaly detection experiment (about 2 minutes, after the training step):

```bash
python -m src.models.unsupervised.isolation_forest --dataset HI-Small
```

Optional AI assistant (Ollama running):

```bash
python -m src.agent.investigator --alert ALERT-000001
python -m src.agent.evaluate_agent --n 20                  # 20-alert evaluation
python -m src.agent.evaluate_agent --recheck --rule-check  # re-score and test the rule, no model needed
```

On a 4 GB GPU, add `--num-gpu 99` (or set the environment variable `AGENT_NUM_GPU=99`) so the whole model runs on the GPU; otherwise Ollama may leave part of it on the CPU.

### Import other payment data

The IBM files are read by their own step. Any other CSV with one payment per row can be imported on the dashboard page **Import data**, or on the command line (better for large files):

```bash
python -m src.ingestion.import_data docs/sample_bank_payments.csv --name sample_bank
python -m src.models.supervised.train_baselines --dataset sample_bank
```

`docs/sample_bank_payments.csv` is an invented Indian bank with 9,350 payments, some of them broken on purpose. Use synthetic or public data only.

- **Needed columns:** date and time, sender account, receiver account and amount. Bank, currency, payment type and laundering label are optional. Known column names are matched automatically and can be corrected.
- **Nothing is dropped silently.** Every row is accepted, or saved with the reason in `data/quarantine/<name>/rejected.csv`.
- **Unclear values are not guessed.** `03/04/2026` can be 3 April or March 4: if the file does not show which, the user must choose. An amount such as `12,50` is rejected, not read as 1250.
- **Split by date,** about 60/20/20 into training, validation and test.
- **No label, no training.** Data without a laundering label is cleaned and gets its features, but no model can be trained on it.
- **Exchange rates** are estimated from payments that change currency. If the file has none, rough built-in values are used and the report says so.
- **Up to 6 million rows,** because the features are built in memory. The upload limit on the page is 500 MB.
- **The published results are not touched.** Imported data has its own folders, and the IBM names are reserved. The alerts in the dashboard always come from the IBM data.

### Streaming with Kafka

```mermaid
flowchart LR
    A[Replay producer<br/>test period, no labels] --> B[(Kafka topic<br/>aml.transactions)]
    B --> C[Live scorer<br/>28 features, XGBoost,<br/>risk tier, SHAP reasons]
    C --> D[(SQLite<br/>outputs/live)]
    D --> E[Dashboard<br/>Live monitor]
```

Replaying the whole test period through Kafka gave exactly the batch results:

| Check | Result |
|---|---|
| Live feature values compared with batch | 24,158,176 compared, 0 different |
| Payments scored live | 862,792 |
| Alerts, live and batch | 10,307 and 10,307: same payments, scores, tiers and top reasons |
| Scoring speed on a laptop | about 5,800 payments per second |
| Typical delay from Kafka to a finished score | about 330 ms, with about 5,250 payments arriving per second |

Needs [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/). Start Kafka and create the topic:

```bash
docker compose up -d --wait
docker exec aml-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --if-not-exists --topic aml.transactions --partitions 1
```

When payments arrive faster than they can be scored, they wait in Kafka and none is lost: with the whole test period sent at full speed, the typical delay grew to 11 seconds.

Then use three terminals:

```bash
python -m src.streaming.stream_scorer                   # 1: wait for "Ready", runs until Ctrl+C
streamlit run app/dashboard.py                          # 2: open the Live monitor page
python -m src.producers.replay_producer --speed 600     # 3: 10 minutes of payments per second
```

The Live monitor page refreshes every 2 seconds. "Alerts from" in the sidebar switches the alert queue and the investigation pages between batch and live alerts. Two checks compare streaming with the batch pipeline:

```bash
python -m src.streaming.check_features    # every live feature value, no Kafka needed
python -m src.streaming.check_alerts      # every live alert, after stream_scorer has run
```

- **Same features live and in batch.** `src/streaming/online_features.py` computes the 28 features one payment at a time. A payment only counts as history once the clock has moved past its minute, which is the batch rule.
- **One partition.** Kafka keeps order only within a partition, and the sender and receiver history needs every payment in time order. More partitions would need a shared store for the account history.
- **No labels on the topic.** `is_laundering` is never sent.
- **Safe to restart.** The scorer re-reads the topic from its first message and rebuilds its results, so a restart gives the same alerts. Payments sent twice count once. Late or invalid messages are kept in a separate table with the reason.

To replay from the beginning, empty the topic first: `docker compose down`, then start Kafka and create the topic again.

### REST API

A small [FastAPI](https://fastapi.tiangolo.com/) service, so another program can use the model without knowing any of this code.

```bash
python -m uvicorn src.api.main:app
```

Wait for "Application startup complete" (loading the account history takes about half a minute), then open http://127.0.0.1:8000/docs to try every endpoint in the browser.

| Endpoint | What it does |
|---|---|
| `GET /health` | Is the API running, and is the model loaded? |
| `POST /score` | Scores one payment: risk score, tier, estimated probability and SHAP reasons |
| `GET /alerts` | The batch alerts, filtered by tier, payment format, minimum risk score or account, in pages |
| `GET /alerts/{alert_id}` | One alert with its reasons |

- **Same scoring as Kafka.** `POST /score` uses the live features, model, risk scorer and reason codes of the Kafka scorer. A unit test sends the same payments through both and compares every alert.
- **Payments must be in time order.** Each scored payment becomes history for the next ones, so an older one is refused (409). The history starts where the test period starts, 9 September 2022, and a restart resets it.
- **Safe to send again.** Repeating a payment with the same `txn_id` returns the first result and counts it once.
- **The true label is never accepted or returned.**
- **Works without the model.** Straight after cloning, the alert endpoints work and `POST /score` answers 503 with the reason.
- **Local use only.** There is no login, the server is reachable from this computer only, and it runs as one process because the account history is in memory.

### Orchestration with Airflow

An Airflow DAG, `aml_batch_pipeline`, rebuilds the whole batch pipeline from the raw CSV in a clean Linux container and checks each stage against the results in this repository.

```mermaid
flowchart LR
    P[prepare] --> I[ingest] --> CI{check} --> F[features] --> CF{check} --> T[train] --> CM{check}
    CM --> E[explain] --> S[score] --> CR{check} --> R[report]
```

- **A check after each stage.** Data is checked against this repository: row counts after ingestion and after the split, and every feature value against `data/features` (when that folder exists). Models, tiers, alerts, reasons and global SHAP importance are checked against an earlier Docker run saved in `outputs/docker_reference/` (see below). Each comparison is `same`, `close` (small differences within the tolerances in `src/pipeline/checks.py`) or `different`. A `different` stops the run.
- **The project's data and results are never overwritten.** The project folder is mounted read-only. Each run works in its own folder in a Docker volume and writes only its report to `outputs/airflow/<run>/` (git-ignored).
- **The same package versions as `requirements.txt`.** The image has a separate Python environment for the pipeline (`airflow/requirements-pipeline.txt`), so Airflow's packages and the pipeline's do not mix.
- **Started by hand.** The data does not change, so the DAG has no schedule.
- **Streaming stays outside Airflow.** The live scorer runs until it is stopped; Airflow is for jobs that start and finish.
- **Local setup only.** `airflow standalone` runs Airflow's services in one container with a SQLite database, reachable from this computer only.

A run needs about 6 GB of free memory in Docker: building the features and training the models each peak at about 4.6 GB. The `prepare` task stops a run at the start when less is free. On Windows, Docker Desktop gets its memory from WSL, by default half of the computer's memory. To give it 12 GB, create `%UserProfile%\.wslconfig` with:

```ini
[wsl2]
memory=12GB
```

Then run `wsl --shutdown` and start Docker Desktop again.

```bash
docker compose up -d --build --wait airflow     # the first build takes a few minutes
docker exec aml-airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated
```

Open http://localhost:8080, log in as `admin` with the password shown, open `aml_batch_pipeline` and press **Trigger**. The run's report is saved to `outputs/airflow/<run>/report.md`.

**Results on the laptop** (12 CPUs, 12 GB for Docker), two runs with the tuned model:

| Step | Time | Peak memory |
|---|---:|---:|
| CSV to Parquet | 25 s | 0.6 GB |
| Features and split | 1 min 43 s | 4.5 GB |
| Train models | 5 min 14 s | 4.5 GB |
| SHAP reason codes | 12 s | 1.2 GB |
| Risk scores and alerts | 15 s | 1.7 GB |
| **Whole run** | **about 8 minutes** | |

| Check | Result |
|---|---|
| Rows after ingestion and after the split | same as published in both runs |
| Feature values against `data/features` | 172,626,058 compared, all identical, in both runs |
| Models, tiers, 10,168 alerts and 30,504 reasons | identical in both Docker runs; the first is the reference |
| Logistic Regression, Docker against the published (Windows) models | identical with all features; without `payment_format` 8,697 instead of 8,699 payments flagged |
| XGBoost, Docker against the published (Windows) models | different trees, see below |

| XGBoost on the test period | Windows (published) | Docker (Linux) |
|---|---:|---:|
| PR-AUC, all features | 0.514 | 0.515 |
| Recall at the validation threshold | 49.0% | 47.3% |
| PR-AUC, without `payment_format` | 0.301 | 0.422 |
| High tier: payments, laundering | 978, 495 | 971, 497 |
| Alerts (High and Medium) | 10,307 | 10,168 |
| Published alerts also in the Docker alerts | | 93.2% |

With all features the two systems agree closely; before the tuning only 83.9% of the alerts matched. Without `payment_format` they do not, so that model should not be judged by a single run.

The rest of this README, the dashboard and the AI assistant's evaluation use the published Windows results.

**Why models are checked against a Docker run, not the published results.** XGBoost picks random rows and columns for each tree (the settings `subsample` and `colsample_bytree`). With the same seed, those picks differ between Windows and Linux, so the trees differ too. Training is repeatable on each system: retraining on the Windows laptop gives the published models to the last digit, and two Docker runs give identical models. The report therefore also compares each run with the published Windows results, for information only. The reference in `outputs/docker_reference/` was made on an x86-64 laptop with 12 CPUs; another kind of computer may give slightly different models.

To make a run the Docker reference, copy its results into the repository and commit them:

```bash
robocopy outputs\airflow\<run>\docker_reference outputs\docker_reference
```

Without a reference, the model and alert checks are skipped and the report says so.

`docker compose stop airflow` stops Airflow and keeps its history. `docker compose --profile airflow down -v` deletes the container, the run history and the run folders.

### Dashboard in Docker

Runs the dashboard in a container, with no Python setup on the computer. Needs Docker Desktop.

```bash
docker compose up -d --build --wait dashboard     # the first build takes a few minutes
```

Then open http://localhost:8501. If `run_dashboard.bat` or `streamlit run` is already running, stop it first: both use port 8501.

- **Opens straight after cloning.** The image contains the code and the published alert and metric files. The account network and sender timeline need `data/features`, and some model performance charts need `outputs/scored`. Both come from the pipeline and are mounted read-only.
- **Cases and AI reports are kept.** They are saved to `outputs/cases` and `outputs/agent` on the computer, so they survive a restart or a rebuild, and the dashboard shows the same cases with or without Docker.
- **The AI assistant uses Ollama on the computer**, not in a container. Start Ollama first. To put the whole model on a 4 GB GPU, add `AGENT_NUM_GPU=99` to a `.env` file next to `docker-compose.yml`.
- **No imports.** The data folder is read-only in the container, so the Import data page needs the dashboard run without Docker.
- **Batch alerts only.** Live results from Kafka are not mounted, so the Live monitor page and the "Live stream" option need the dashboard run without Docker.
- **Local use only.** The dashboard has no login and is reachable from this computer only.

After changing the code, run the same command again to rebuild. `docker compose stop dashboard` stops it.

### Tests

```bash
python -m pytest
```

Unit tests cover ingestion, importing other data, features, model training, tuning, the Isolation Forest comparison, reason codes, risk scoring, the dashboard's data layer, the AI assistant's tools, streaming, the API, and the Airflow DAG and its checks (without Airflow installed). GitHub Actions runs them on every push (`.github/workflows/tests.yml`).

## Repository structure

```text
real-time-aml-detection-platform/
├── app/                  Streamlit dashboard (pages, charts, case storage, theme)
├── config/               config.yaml (Kafka address and topic names)
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_ml_model_development.ipynb  first trial on generated data, not AML data
│   ├── 03_data_validation.ipynb     data checks and split decision
│   └── 04_baseline_results.ipynb    results and findings
├── outputs/
│   ├── alerts/           alerts table with reasons
│   ├── docker_reference/ results of a Docker run, which Airflow runs are checked against
│   ├── figures/          SHAP global importance chart
│   ├── metrics/          model, alert-budget, payment-format, tier and Isolation Forest results
│   └── reports/          alerts with top SHAP reasons
├── src/
│   ├── ingestion/        CSV to Parquet with validation and quarantine; import of other banks' data
│   ├── features/         leakage-safe features and chronological split
│   ├── models/           baseline models and tuning (supervised), Isolation Forest (unsupervised)
│   ├── evaluation/       metrics
│   ├── explain/          SHAP reason codes
│   ├── scoring/          risk score, tiers, alerts
│   ├── agent/            experimental AI investigation assistant
│   ├── schema/           Kafka message format and validation
│   ├── producers/        replays past payments into Kafka
│   ├── api/              FastAPI service: score a payment, look up alerts
│   ├── streaming/        live features, live scoring and the live-vs-batch checks
│   └── pipeline/         Airflow tasks: run folders, pipeline steps and checks
├── tests/unit/           pytest unit tests
├── .github/workflows/    runs the tests on every push
├── airflow/              Airflow image (Dockerfile, pipeline packages) and dags/
├── Dockerfile            dashboard image (.dockerignore lists what goes in)
├── docker-compose.yml    Kafka broker, Airflow and the dashboard for local use
├── requirements.txt
├── requirements-tuning.txt  extra packages for the tuning step (Optuna, MLflow)
└── run_dashboard.bat     Windows launcher for the dashboard
```

Raw data, Parquet files, trained models, case databases and AI reports are git-ignored.

## What was built

- [x] Ingestion and validation (Parquet, quarantine)
- [x] Data validation notebook and split decision
- [x] Leakage-safe behavioural features
- [x] Pattern features: fan-in, fan-out, pass-through, cycles
- [x] Logistic Regression and XGBoost baselines with payment-format ablation and alert-budget evaluation
- [x] SHAP reason codes for every alert
- [x] 0-100 risk score, tiers, calibrated probability and alerts table
- [x] Streamlit dashboard with case management
- [x] Unit tests (pytest)
- [x] AI investigation assistant: evaluated on 3 x 20 alerts (useful for summaries, not for decisions)
- [x] Checked whether graph features could catch non-ACH laundering (unlikely, see Findings)
- [x] Anomaly detection with an Isolation Forest: tested, adds nothing to XGBoost, not used in the risk score
- [x] Streaming with Apache Kafka: replay, live features, live scoring and a live dashboard view
- [x] Orchestration with Apache Airflow: rebuilds the batch pipeline from the raw CSV in Docker, with a check after each stage
- [x] Docker image for the dashboard
- [x] Tests on every push with GitHub Actions
- [x] REST API with FastAPI: score a payment, look up alerts
- [x] XGBoost tuning with Optuna, tracked in MLflow, decided on validation over five seeds; now the published model
- [x] Import of other banks' data: column matching, cleaning, quality report, features and split

### Possible future work

- **Test on another dataset.** All results come from HI-Small, on days after the training period. IBM's LI-Small, where laundering is rarer, would show how well the model carries over to data it was not built on.
- **Recall per laundering pattern.** The dataset's patterns file names the scheme behind many laundering payments. Used only after training, it would show which schemes the model misses.
- **Compare with a graph neural network,** which learns from the account network itself. It would be a project of its own.
- **The larger datasets (HI-Medium, HI-Large).** Building features for HI-Small's 5 million transactions already peaks at about 4.5 GB of memory, so these would need the feature step rewritten to work in parts, or a bigger machine.

## Data and limitations

- Data: IBM's synthetic AML transactions, generated by a multi-agent simulation and described in Altman et al., [*Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*](https://arxiv.org/abs/2306.16424) (2023). The data is released under the CDLA-Sharing-1.0 licence and is not included in this repository.
- Results come from synthetic data and do not show real-bank performance.
- The models were trained and tested on HI-Small only.
- The models lean on payment format and currently miss non-ACH laundering.
- Scores, reason codes and AI reports are signals for human review, not proof of wrongdoing.

## Team

Team project by Fayyaz Khan ([@fayyazkhan08](https://github.com/fayyazkhan08)), Atharva Bhardwaj ([@Atharva0630](https://github.com/Atharva0630)) and Divyanshu Ranjan ([@divyanshusvm](https://github.com/divyanshusvm)). The pipeline, models and dashboard were implemented by Atharva Bhardwaj.

Team repository: [fayyazkhan08/real-time-aml-detection-platform](https://github.com/fayyazkhan08/real-time-aml-detection-platform)

## License

[MIT](LICENSE)