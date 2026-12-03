# Real-Time AML Detection Platform

An Anti-Money Laundering (AML) analytics platform designed to identify potentially suspicious financial transactions, detect unusual money-transfer behaviour, analyse relationships between accounts, and support compliance investigations.

> **Project status:** Initial project structure and configuration files have been created. The capabilities described below are the project scope and implementation plan; they should not be considered production-ready features until implemented and tested.

---

## 1. Business Problem

Criminals may move illegal funds through multiple bank accounts and transactions to conceal the origin, destination, and ownership of money. Traditional rule-based monitoring can miss complex patterns, unusual behaviour, and relationships spread across many transactions.

This project aims to build a data-driven AML detection platform that helps identify suspicious activity and prioritise transactions or accounts for further investigation.

## 2. Project Objectives

- Identify potentially suspicious transaction patterns.
- Detect unusual transfers and deviations from normal transaction behaviour.
- Analyse relationships and flows between sender and receiver accounts.
- Generate transaction- and account-level risk scores.
- Create explainable alerts that compliance teams can review.
- Visualise suspicious money flows through an account-transaction network.
- Evaluate detection performance while accounting for highly imbalanced financial data.

## 3. Planned Features

| Feature | Description |
|---|---|
| Transaction ingestion | Load and validate transaction records from the PaySim dataset. |
| Data quality checks | Check missing values, duplicates, invalid amounts, and inconsistent records. |
| Feature engineering | Create behavioural features such as transaction frequency, amount patterns, balance changes, and account activity windows. |
| Supervised detection | Train classification models to identify transactions labelled as fraudulent or suspicious in the dataset. |
| Anomaly detection | Use unsupervised methods to flag unusual transaction behaviour. |
| Account network analysis | Represent accounts and transfers as a graph and analyse suspicious connections or paths. |
| Risk scoring | Combine model outputs and relevant indicators into a prioritised risk score. |
| Alert generation | Produce investigation-ready alerts with relevant transaction and account context. |
| Visualisation | Present trends, risk distributions, account relationships, and suspicious flows. |

## 4. Dataset

**Primary dataset:** PaySim synthetic financial transactions.

- Approximate size: 6.36 million transaction records.
- Data type: Synthetic mobile-money transaction data.
- Intended use: Experimentation, model development, and evaluation of fraud/AML detection approaches.

The dataset is synthetic. Results obtained from it do not establish real-world bank deployment performance or regulatory compliance.

Before training, inspect the dataset schema and document the meaning of each field. In particular, verify the target label, transaction types, account identifiers, balances, and amount fields rather than assuming their definitions.

### Data handling principles

- Keep raw data unchanged.
- Store processed data separately from raw data.
- Do not commit large datasets, credentials, or personally identifiable information to Git.
- Record preprocessing steps so experiments can be reproduced.
- Use time-aware train/test splits where appropriate to reduce information leakage.

## 5. Planned Machine Learning Approaches

### Supervised learning

These models can learn from labelled examples in the dataset.

- **Random Forest:** A tree-ensemble baseline for transaction classification.
- **XGBoost:** A gradient-boosted tree model for learning complex patterns in tabular transaction data.

### Unsupervised learning and anomaly detection

These approaches can help identify unusual behaviour, including patterns not represented in labelled examples.

- **Isolation Forest:** Anomaly detection by isolating unusual observations.
- **Clustering:** Group similar transaction or account behaviours and investigate outliers or unusual clusters.

### Graph analytics

Model the transaction system as a network:

- Nodes represent accounts.
- Directed edges represent transfers between accounts.
- Edge attributes can include transaction amount, time, and transaction type.

Graph analysis can help investigate connected accounts, repeated transfers, intermediary accounts, and potentially suspicious money-flow paths. A graph pattern is an investigation signal, not proof of criminal activity.

## 6. Proposed System Workflow

```text
PaySim Dataset
      |
      v
Data Ingestion and Validation
      |
      v
Data Cleaning and Feature Engineering
      |
      +-------------------------------+
      |               |               |
      v               v               v
Supervised Models  Anomaly Models  Graph Analytics
(XGBoost,          (Isolation      (Account and
 Random Forest)     Forest,         transaction
                    Clustering)     relationships)
      |               |               |
      +---------------+---------------+
                      |
                      v
              Risk Scoring Layer
                      |
                      v
                Alert Generation
                      |
                      v
          Investigation UI / Visualisation
```

This is the intended workflow. Components will be connected as development progresses.

## 7. Repository Structure

The current repository scaffold is organised as follows:

```text
real-time-aml-detection-platform/
|
|-- airflow/       # Workflow orchestration and scheduled pipelines
|-- app/           # Application entry point and user-facing components
|-- config/        # Application and pipeline configuration
|-- data/          # Dataset storage and data organisation
|-- docker/        # Container and deployment configuration
|-- docs/          # Project documentation and design notes
|-- notebooks/     # Exploratory data analysis and experiments
|-- outputs/       # Generated reports, charts, and model outputs
|-- scripts/       # Utility and execution scripts
|-- src/           # Core source code
|-- tests/         # Unit and integration tests
|
|-- LICENSE
|-- Makefile
|-- project_structure.txt
|-- pyproject.toml
|-- README.md
```

The descriptions above indicate the intended responsibility of each directory. Update this section if the implementation assigns a different responsibility to a folder.

## 8. Technology and Tools

The planned tools and techniques include:

- **Language:** Python
- **Data processing:** pandas, NumPy
- **Machine learning:** scikit-learn, XGBoost
- **Graph analytics:** NetworkX (or another graph library if selected)
- **Visualisation:** Matplotlib, Seaborn, Plotly, or a selected graph visualisation tool
- **Workflow orchestration:** Apache Airflow
- **Containerisation:** Docker
- **Testing:** pytest

The final dependencies and supported versions should be maintained in `pyproject.toml`. Tools listed here are planned choices and should be removed if they are not adopted.

## 9. Model Evaluation Strategy

Fraud and suspicious-transaction datasets are often highly imbalanced. Accuracy alone can therefore be misleading.

Evaluate models using:

- **Precision:** Of the transactions flagged, how many are actually positive?
- **Recall:** Of the actual positive transactions, how many were detected?
- **F1-score:** Harmonic mean of precision and recall.
- **PR-AUC:** Useful for evaluating performance on imbalanced classification data.
- **ROC-AUC:** Measures ranking performance across classification thresholds.
- **Confusion matrix:** Shows true positives, false positives, true negatives, and false negatives.

Also document the decision threshold, false-positive workload, and detection coverage. Split data before fitting preprocessing steps, and fit scalers or encoders on training data only.

## 10. Risk Scoring and Alerts

A future alert record should provide enough context for an analyst to understand why it was generated. Useful fields may include:

- Alert ID and timestamp.
- Transaction ID and involved account identifiers.
- Model risk score and selected decision threshold.
- Triggering indicators or contributing features.
- Related transactions or graph connections.
- Review status, analyst notes, and final disposition.

Risk scores should support prioritisation, not be presented as a definitive determination that a transaction is criminal.

## 11. Getting Started

### Prerequisites

- Python version supported by the project's `pyproject.toml`.
- Git.
- Access to the PaySim dataset.
- Docker and Apache Airflow only when running the corresponding components.

### Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/fayyazkhan08/real-time-aml-detection-platform.git
   cd real-time-aml-detection-platform
   ```

2. Create and activate a virtual environment:

   **Windows PowerShell**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **Linux / macOS**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install project dependencies using the package configuration maintained in `pyproject.toml`. Add the exact installation command here once the dependency groups and package configuration are finalised.

4. Place the dataset in the appropriate location under `data/`. Keep raw data separate from processed data and follow the repository's data-handling rules.

5. Follow the component-specific instructions in `docs/` as ingestion, training, orchestration, and application workflows are implemented.

> **Development note:** The repository is currently at the initial scaffold stage. Do not assume that a complete end-to-end pipeline or application can be launched until its entry points and run commands have been added and tested.

## 12. Responsible Use and Limitations

- This project is an educational and technical prototype, not a certified AML compliance system.
- PaySim is synthetic and may not represent the full complexity of real banking activity.
- Model predictions and graph patterns are signals for human review, not proof of wrongdoing.
- False positives and false negatives must be measured and documented.
- Any real-world use would require appropriate data governance, security, privacy controls, auditability, human oversight, and review against applicable laws and regulatory requirements.

## 13. Roadmap

- [ ] Inspect and document the PaySim dataset schema.
- [ ] Build data ingestion and validation.
- [ ] Perform exploratory data analysis.
- [ ] Implement transaction feature engineering.
- [ ] Establish baseline classification models.
- [ ] Train and evaluate Random Forest and XGBoost.
- [ ] Implement Isolation Forest and clustering experiments.
- [ ] Build account-transaction graph representation.
- [ ] Develop graph-based indicators and visualisations.
- [ ] Implement risk scoring and alert generation.
- [ ] Connect the application interface to the detection pipeline.
- [ ] Add automated tests, logging, and reproducible workflows.
- [ ] Containerise and document deployment.

## 14. Intended Audience

This project demonstrates practical skills relevant to:

- Data Science and Machine Learning.
- Big Data processing and pipeline development.
- Financial crime analytics and AML monitoring.
- Graph analytics and anomaly detection.
- Model evaluation, explainability, and risk prioritisation.

It is intended as a portfolio and learning project relevant to roles and teams in banking, financial services, consulting, and financial compliance.

---

## Author

**Fayyaz Khan**, **Atharva Bhardwaj**, **Divyanshu Ranjan**

GitHub: [@fayyazkhan08](https://github.com/fayyazkhan08) [@Atharva0630](https://github.com/Atharva0630) [@divyanshusvm](https://github.com/divyanshusvm)

Repository: [real-time-aml-detection-platform](https://github.com/fayyazkhan08/real-time-aml-detection-platform)
