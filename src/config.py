"""Settings from config/config.yaml."""

import os
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "config.yaml"


def load_config(path=CONFIG_PATH):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    # lets another computer or a container point at a different broker
    address = os.environ.get("KAFKA_BOOTSTRAP_SERVERS")
    if address:
        config["kafka"]["bootstrap_servers"] = address
    return config
