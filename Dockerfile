# Streamlit dashboard. Contains the code and the published alert and metric files,
# so it opens on its own. Feature files, saved cases and AI reports are mounted by
# docker-compose.yml:  docker compose up -d --build --wait dashboard
FROM python:3.13-slim

WORKDIR /app

# Only what the dashboard imports, not Jupyter, XGBoost or Kafka.
# "-c" takes every version from requirements.txt, so there is no second list to maintain.
COPY requirements.txt .
RUN pip install --no-cache-dir -c requirements.txt streamlit pandas numpy pyarrow requests

COPY .streamlit ./.streamlit
COPY app ./app
COPY src ./src
COPY outputs ./outputs

# Run as a normal user, who may write only to the case and AI report folders
RUN useradd --create-home appuser \
 && mkdir -p outputs/cases outputs/agent \
 && chown appuser outputs/cases outputs/agent
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=6 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"]

CMD ["python", "-m", "streamlit", "run", "app/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.fileWatcherType=none"]