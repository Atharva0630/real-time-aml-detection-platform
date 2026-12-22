# Airflow 3.4.1 with a separate Python environment for the pipeline.
#
# Airflow keeps its own packages. The pipeline steps run with
# /opt/pipeline-venv/bin/python, which has the same package versions as
# requirements.txt, so a rebuild in Docker can match the published results.
#
# Built by docker-compose.yml:  docker compose up -d --build --wait airflow
FROM apache/airflow:3.4.1-python3.13

USER root

# OpenMP runtime for XGBoost's multi-threaded training (small; often already there)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && apt-get autoremove -yqq --purge \
 && apt-get clean \
 && rm -rf /var/lib/apt/lists/*

COPY requirements-pipeline.txt /tmp/requirements-pipeline.txt

# 1. Everything except XGBoost, with normal dependency resolution.
# 2. XGBoost without dependencies: its Linux package also asks for NVIDIA's NCCL
#    library (about 300 MB, GPU only). numpy and scipy, which it needs, are
#    installed in step 1.
# 3. Import every package once, so a missing dependency fails the build, not a run.
# (tr removes Windows line endings, in case git checked the file out with them.)
RUN tr -d '\r' < /tmp/requirements-pipeline.txt > /tmp/requirements.txt \
 && grep -v '^xgboost==' /tmp/requirements.txt > /tmp/requirements-main.txt \
 && python -m venv /opt/pipeline-venv \
 && /opt/pipeline-venv/bin/pip install --isolated --no-cache-dir -r /tmp/requirements-main.txt \
 && /opt/pipeline-venv/bin/pip install --isolated --no-cache-dir --no-deps \
        "$(grep '^xgboost==' /tmp/requirements.txt)" \
 && /opt/pipeline-venv/bin/python -c "import numpy, pandas, pyarrow, scipy, sklearn, xgboost, shap, matplotlib; print('pipeline packages:', 'pandas', pandas.__version__, 'xgboost', xgboost.__version__)" \
 && rm /tmp/requirements*.txt \
 && mkdir -p /opt/runs \
 && chown airflow:0 /opt/runs

USER airflow

ENV AML_PIPELINE_PYTHON=/opt/pipeline-venv/bin/python \
    AML_RUNS_ROOT=/opt/runs
