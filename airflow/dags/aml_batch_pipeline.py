"""
### AML batch pipeline: rebuild from the raw CSV and check the results

Runs the five batch steps from the README ("Run the pipeline") on HI-Small, in a
fresh folder for every run, and checks each stage:

* data (row counts, every feature value) against the project's published data;
* models, tiers, alerts and reasons against an earlier Docker run saved in
  `outputs/docker_reference`. XGBoost's random row and column sampling gives
  different trees on Windows and Linux, so the published results (trained on
  Windows) are compared for information only.

```
prepare -> ingest -> check_ingest -> features -> check_features -> train
        -> check_models -> explain -> score -> check_results -> report
```

* Started by hand (**Trigger**): the data does not change, so there is no schedule.
* The project folder is mounted read-only: runs never overwrite its data or results.
  Each run writes about 1 GB to the `pipeline-runs` Docker volume; older runs are
  removed (see `keep_runs`).
* `report` always runs and writes a summary to `outputs/airflow/<run>/report.md`
  in the project, with this run's results in `outputs/airflow/<run>/docker_reference/`.
  The run fails if any check found a real difference.

Code: `src/pipeline/batch_run.py` (tasks) and `src/pipeline/checks.py` (checks).
"""

from datetime import timedelta

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

# AML_PROJECT_DIR and AML_PIPELINE_PYTHON come from docker-compose.yml and the image.
COMMAND = ('PYTHONPATH="$AML_PROJECT_DIR" exec "$AML_PIPELINE_PYTHON" '
           '-m src.pipeline.batch_run {}')

ENV = {
    # one folder per run; ":" and "+" from the run id are left out of the folder name
    "AML_RUN_NAME": "{{ run_id | replace(':', '') | replace('+', '_') }}",
    "AML_MIN_FREE_MEMORY_GB": "{{ params.min_free_memory_gb }}",
    "AML_KEEP_RUNS": "{{ params.keep_runs }}",
    "PYTHONDONTWRITEBYTECODE": "1",   # the project folder is read-only
    "PYTHONUNBUFFERED": "1",          # show step output in the log as it happens
}

STEPS = {
    "ingest": "Raw CSV to validated Parquet (`src.ingestion.csv_to_parquet`).",
    "features": "28 features and the time-based split (`src.features.build_features`). "
                "Uses the most memory.",
    "train": "Logistic Regression and XGBoost, with and without payment format "
             "(`src.models.supervised.train_baselines`).",
    "explain": "SHAP reason codes for the model's alerts (`src.explain.reason_codes`).",
    "score": "Risk scores, tiers and the alert queue (`src.scoring.risk_scoring`).",
}
CHECK_AFTER = {"ingest": "ingest", "features": "features", "train": "models", "score": "results"}


def task(task_id, args, doc, **kwargs):
    return BashOperator(task_id=task_id, bash_command=COMMAND.format(args), env=ENV,
                        append_env=True, doc_md=doc, **kwargs)


with DAG(
    dag_id="aml_batch_pipeline",
    description="Rebuild the HI-Small batch pipeline from the raw CSV and check it "
                "against the published results",
    schedule=None,
    start_date=pendulum.datetime(2026, 12, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    dagrun_timeout=timedelta(hours=6),
    default_args={
        "retries": 1,
        "retry_delay": timedelta(minutes=2),
        "execution_timeout": timedelta(hours=2),
        "do_xcom_push": False,
    },
    params={
        "min_free_memory_gb": Param(
            6, type="number", minimum=1,
            title="Free memory needed (GB)",
            description="Stop at the start if Docker has less memory free than this."),
        "keep_runs": Param(
            2, type="integer", minimum=1, maximum=10,
            title="Run folders to keep",
            description="Older run folders in the pipeline-runs volume are deleted."),
    },
    tags=["aml", "batch"],
) as dag:
    dag.doc_md = __doc__

    tasks = [task("prepare", "prepare", "Creates the run folder; checks the raw CSV, the "
                  "published results and free memory.", retries=0)]
    for name, doc in STEPS.items():
        tasks.append(task(name, f"step {name}", doc))
        if name in CHECK_AFTER:
            stage = CHECK_AFTER[name]
            tasks.append(task(f"check_{stage}", f"check {stage}",
                              f"Compares the {stage} output with the published results.",
                              retries=0))
    tasks.append(task("report", "report", "Summary of every step and check; runs even "
                      "when something failed.", retries=0, trigger_rule="all_done"))

    for upstream, downstream in zip(tasks, tasks[1:]):
        upstream >> downstream
