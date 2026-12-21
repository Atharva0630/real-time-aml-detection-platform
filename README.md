# Real-Time AML Detection Platform

**Team project** by Fayyaz Khan, Atharva Bhardwaj and Divyanshu Ranjan.

Explainable anti-money-laundering (AML) detection on IBM's synthetic AML transactions dataset (HI-Small, 5.08 million transactions). The pipeline ingests and validates raw transactions, builds leakage-safe behavioural features, scores every transaction with XGBoost, explains each alert with SHAP reason codes, turns scores into a 0-100 risk score with High/Medium/Low tiers, and serves the alerts in a Streamlit investigation dashboard with case management.

> **Status (December 2026):** the batch pipeline, risk scoring and dashboard work end to end on HI-Small. The same model also scores payments live from Kafka and raises the same alerts. An AI investigation assistant is experimental. Orchestration (Airflow) and a Docker image for the dashboard are planned; see [Roadmap](#roadmap).
>
> This is an educational prototype on synthetic data, not a certified AML compliance system.

## Results

Test period: 9-10 September 2022, **862,792 transactions, 956 laundering (0.11%)**. Thresholds and tier cut-offs were chosen on the validation period. The test period only reports results; it was scored twice, before and after the pattern features were added, and both results are shown below.

| Model | Features | PR-AUC | ROC-AUC | Recall in top 1% of scores |
|---|---|---:|---:|---:|
| **XGBoost** | all | **0.400** | 0.983 | **74.7%** |
| XGBoost | without `payment_format` | 0.276 | 0.950 | 64.2% |
| Logistic Regression | all | 0.043 | 0.976 | 43.1% |
| Logistic Regression | without `payment_format` | 0.022 | 0.958 | 25.4% |

A random model scores a PR-AUC equal to the laundering rate (about 0.001), so XGBoost's 0.400 is roughly 360 times better than chance.

**Risk tiers on the test period** (cut-offs set by review capacity on validation):

| Tier | Transactions | Precision | Laundering caught | Cumulative recall |
|---|---:|---:|---:|---:|
| High (top 0.1%) | 931 (0.11%) | 43.5% | 405 | 42.4% |
| Medium (next 0.9%) | 8,665 (1.00%) | 3.7% | 319 | 75.7% |
| Low | 853,196 (98.89%) | 0.03% | 232 | 100% |

**Findings**

- **Payment format is a shortcut in this dataset.** ACH carries 834 of the 956 laundering cases in the test period (87%), and `payment_format` is the largest SHAP driver. Without it, XGBoost still reaches PR-AUC 0.276 from behavioural features alone.
- **Known gap:** at the validation-chosen threshold, XGBoost catches **0 of the 122 non-ACH laundering cases**. Graph features were the planned fix, but the training and validation data suggest they would not help:
  - About 91% of non-ACH laundering is payments sent by 15 very large hub accounts, out of about 416,000 accounts (more than 5,000 outgoing payments each in 8 days). Only about 0.14% of those hubs' payments are laundering.
  - Within the hubs, none of 14 signals separates laundering from ordinary payments, including amount, timing, repeat payments and how connected the receiver is within two hops. Every AUC was between 0.45 and 0.53, where 0.5 is a coin toss. Each signal was tested on its own, so a combination could still hold something.
- Pattern features (fan-in, fan-out, pass-through, cycles) raised XGBoost's PR-AUC from 0.373 to 0.400 and top-1% recall from 71.2% to 74.7%.
- The most common top reasons among the 605 test alerts are "first payment between these two accounts" (387) and "dormant sender suddenly active" (148).
- Probabilities are calibrated on validation with isotonic regression; in the top bin the model predicted 72.5% laundering against 72.4% actual on the test period.

Full analysis: [`notebooks/04_baseline_results.ipynb`](notebooks/04_baseline_results.ipynb).

### AI investigation assistant: evaluation

The first version also recommended escalate, monitor or close. It was tested on 20 High-tier test alerts, 10 laundering and 10 not. The assistant never sees the labels.

| Measure | Result |
|---|---:|
| Laundering alerts it recommended escalating | 3 of 10 |
| Non-laundering alerts it recommended escalating | 2 of 10 |
| Reports where every transaction ID and amount matches the data | 20 of 20 |
| Reports with no unsupported or contradictory claim | 10 of 20 |
| Average time per alert (Qwen3 4B, RTX 3050 4 GB) | 50 s |

3 against 2 is no better than chance on this sample. All 20 recommendations also match a fixed rule: escalate if the tools found a money loop or a strong pass-through, otherwise monitor. That rule needs no language model, so it was run on all 931 High-tier alerts:

| Signal | Alerts flagged | Laundering if flagged | Laundering if not flagged | Same number picked by risk score |
|---|---:|---:|---:|---:|
| Money loop | 120 | 23.3% | 46.5% | 86.7% |
| Strong pass-through | 153 | 76.5% | 37.0% | 85.6% |
| Either (the assistant's rule) | 248 | 51.2% | 40.7% | 75.8% |

- **The risk score is the better guide.** For the same number of alerts it finds more laundering than either signal.
- **A money loop is a real warning sign, but the score already counts it.** On validation, 7.7% of laundering transactions have one against 0.1% of normal ones. Inside the High tier it is not extra evidence: a payment back to the sender is already a top-3 reason for 74% of the alerts with a direct loop.
- **A strong pass-through stands out only inside this tier.** Among validation ACH payments it is no more common in laundering (24.5%) than in normal payments (27.8%).
- **What changed:** the assistant no longer recommends an action. The risk score ranks alerts, the assistant summarises evidence, and the analyst decides.
- The usual unsupported claim was calling activity "normal" when no tool measured that.
- The test-period figures were not used to change any model or threshold.

**Second evaluation.** The version without recommendations was tested on 20 different High-tier alerts:

| Measure | First version | Second version |
|---|---:|---:|
| Every transaction ID and amount matches the data | 20 of 20 | 20 of 20 |
| Passes the automatic consistency check | 10 of 20 | 20 of 20 |
| No wrong or unsupported statement found when read in full | not done | 14 of 20 |

The automatic check cannot see every mistake. The typical one left is a wrong label, such as calling several payments from one account "fan-in from many accounts". The assistant stays experimental, and its reports need checking against the transactions.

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
| 3. Train | `src/models/supervised/train_baselines.py` | Trains Logistic Regression and XGBoost with and without `payment_format`; picks thresholds on validation; evaluates alert budgets | `outputs/models/`, `outputs/metrics/` |
| 4. Explain | `src/explain/reason_codes.py` | Exact TreeSHAP values from XGBoost turned into plain-English reasons per alert | `outputs/reports/`, `outputs/figures/` |
| 5. Score | `src/scoring/risk_scoring.py` | 0-100 risk score, High/Medium/Low tiers, calibrated probability, alerts table | `outputs/alerts/`, `outputs/metrics/` |
| 6. Dashboard | `app/dashboard.py` | Overview, alert queue, investigation view, model performance, case management | `outputs/cases/` (SQLite, git-ignored) |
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

Run `streamlit run app/dashboard.py` (or double-click `run_dashboard.bat` on Windows). It opens straight after cloning, using the alert and metric files already in `outputs/`; the account-level views need the feature files from pipeline step 2.

- **Overview:** transactions scored, alert counts by tier, open cases, alerts over time, alerts by payment format and the most common reasons.
- **Live monitor:** payments scored from Kafka as they arrive, with speed, delay and the newest alerts.
- **Alert queue:** highest risk first, filtered by tier, case status, payment format, minimum risk score, date range and account ID.
- **Investigation:** per alert, tabs for *Why flagged* (SHAP reasons), *Account network*, *Sender timeline*, *AI investigation* and *Case*.
- **Case management:** status (New, In review, Escalated, Closed - false positive, Closed - reported), assignee and notes, stored in SQLite.
- **Model performance:** laundering caught against review budget, calibration and global SHAP importance.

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

Optional AI assistant (Ollama running):

```bash
python -m src.agent.investigator --alert ALERT-000001
python -m src.agent.evaluate_agent --n 20                  # 20-alert evaluation
python -m src.agent.evaluate_agent --recheck --rule-check  # re-score and test the rule, no model needed
```

On a 4 GB GPU, add `--num-gpu 99` (or set the environment variable `AGENT_NUM_GPU=99`) so the whole model runs on the GPU; otherwise Ollama may leave part of it on the CPU.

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
| Alerts, live and batch | 9,596 and 9,596: same payments, scores, tiers and top reasons |
| Scoring speed on a laptop | about 6,600 payments per second |
| Typical delay from Kafka to a finished score | 145 ms, with about 4,350 payments arriving per second |

Needs [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/). Start Kafka and create the topic:

```bash
docker compose up -d --wait
docker exec aml-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --if-not-exists --topic aml.transactions --partitions 1
```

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

### Tests

```bash
python -m pytest
```

Unit tests cover ingestion, features, model training, reason codes, risk scoring, the dashboard's data layer and the AI assistant's tools.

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
│   ├── figures/          SHAP global importance chart
│   ├── metrics/          model, alert-budget, payment-format and tier results
│   └── reports/          alerts with top SHAP reasons
├── src/
│   ├── ingestion/        CSV to Parquet with validation and quarantine
│   ├── features/         leakage-safe features and chronological split
│   ├── models/           baseline models (supervised); unsupervised planned
│   ├── evaluation/       metrics
│   ├── explain/          SHAP reason codes
│   ├── scoring/          risk score, tiers, alerts
│   ├── agent/            experimental AI investigation assistant
│   ├── schema/           Kafka message format and validation
│   ├── producers/        replays past payments into Kafka
│   ├── streaming/        live features, live scoring and the live-vs-batch checks
│   └── graph/            placeholder
├── tests/unit/           pytest unit tests
├── airflow/dags/         placeholder for planned orchestration
├── docker-compose.yml    single Kafka broker for local use
├── requirements.txt
└── run_dashboard.bat     Windows launcher for the dashboard
```

Raw data, Parquet files, trained models, case databases and AI reports are git-ignored.

## Roadmap

- [x] Ingestion and validation (Parquet, quarantine)
- [x] Data validation notebook and split decision
- [x] Leakage-safe behavioural features
- [x] Pattern features: fan-in, fan-out, pass-through, cycles
- [x] Logistic Regression and XGBoost baselines with payment-format ablation and alert-budget evaluation
- [x] SHAP reason codes for every alert
- [x] 0-100 risk score, tiers, calibrated probability and alerts table
- [x] Streamlit dashboard with case management
- [x] Unit tests (pytest)
- [x] AI investigation assistant: evaluated on 2 x 20 alerts (useful for summaries, not for decisions)
- [x] Checked whether graph features could catch non-ACH laundering (unlikely, see Findings)
- [ ] Anomaly detection (Isolation Forest)
- [x] Streaming with Apache Kafka: replay, live features, live scoring and a live dashboard view
- [ ] Orchestration with Apache Airflow
- [ ] Docker image for the dashboard
- [ ] Run on the HI-Large dataset

## Data and limitations

- Data: IBM's synthetic AML transactions, generated by a multi-agent simulation and described in Altman et al., [*Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*](https://arxiv.org/abs/2306.16424) (2023). The data is released under the CDLA-Sharing-1.0 licence and is not included in this repository.
- Results come from synthetic data and do not show real-bank performance.
- The models lean on payment format and currently miss non-ACH laundering.
- Scores, reason codes and AI reports are signals for human review, not proof of wrongdoing.

## Team

Team project by Fayyaz Khan ([@fayyazkhan08](https://github.com/fayyazkhan08)), Atharva Bhardwaj ([@Atharva0630](https://github.com/Atharva0630)) and Divyanshu Ranjan ([@divyanshusvm](https://github.com/divyanshusvm)). The pipeline, models and dashboard were implemented by Atharva Bhardwaj.

Team repository: [fayyazkhan08/real-time-aml-detection-platform](https://github.com/fayyazkhan08/real-time-aml-detection-platform)

## License

[MIT](LICENSE)
