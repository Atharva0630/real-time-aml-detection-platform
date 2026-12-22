"""
Commands the Airflow DAG runs (airflow/dags/aml_batch_pipeline.py).

Each Airflow run rebuilds the batch pipeline from the raw CSV in its own folder,
so the project's own data and results are never overwritten, then checks the
rebuild: data against the published counts and data/features, models and alerts
against an earlier Docker run saved in outputs/docker_reference (src/pipeline/checks.py
explains why). The report task copies this run's results to
outputs/airflow/<run>/docker_reference/, ready to become the reference.

    python -m src.pipeline.batch_run prepare          run folder, input and memory checks
    python -m src.pipeline.batch_run step ingest      one pipeline step (see STEPS)
    python -m src.pipeline.batch_run check ingest     one check (ingest, features, models, results)
    python -m src.pipeline.batch_run report           summary of the run; fails if a check failed

The pipeline steps are the same commands as in the README ("Run the pipeline"),
started from the run folder. The run folder's data/raw points to the project's raw data.

Environment (set by docker-compose.yml, the image and the DAG)
    AML_RUNS_ROOT          folder that holds every run (default /opt/runs)
    AML_RUN_NAME           this run's folder name inside AML_RUNS_ROOT
    AML_PROJECT_DIR        the project: raw data and published results (default /opt/project)
    AML_REPORTS_DIR        where each run's report is copied (optional)
    AML_MIN_FREE_MEMORY_GB stop before starting if less memory is free (default 6)
    AML_KEEP_RUNS          run folders to keep, this one included (default 2)
"""

import argparse
import json
import os
import platform
import re
import runpy
import shutil
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd

from src.pipeline import checks

DATASET = "HI-Small"
FOLDER = DATASET.lower().replace("-", "_")

# step name -> (module run with --dataset, folders inside the run folder emptied first)
STEPS = {
    "ingest": ("src.ingestion.csv_to_parquet", [f"data/processed/{FOLDER}", f"data/quarantine/{FOLDER}"]),
    "features": ("src.features.build_features", [f"data/features/{FOLDER}"]),
    "train": ("src.models.supervised.train_baselines", []),
    "explain": ("src.explain.reason_codes", []),
    "score": ("src.scoring.risk_scoring", []),
}
CHECKS = list(checks.CHECK_LABELS)

RAW_CSV = f"data/raw/ibm_aml/{DATASET}_Trans.csv"
PUBLISHED = {
    "summary": f"outputs/metrics/{FOLDER}_baseline_summary.csv",
    "budgets": f"outputs/metrics/{FOLDER}_alert_budgets.csv",
    "tiers": f"outputs/metrics/{FOLDER}_risk_tiers.csv",
    "shap": f"outputs/metrics/{FOLDER}_shap_global.csv",
    "alerts": f"outputs/alerts/{FOLDER}_alerts.csv",
    "explained": f"outputs/reports/{FOLDER}_alerts_explained.csv",
}
# Results of an earlier Docker run: what models, tiers and alerts are checked against.
DOCKER_REFERENCE = "outputs/docker_reference"
REFERENCE = {key: f"{DOCKER_REFERENCE}/{Path(path).name}" for key, path in PUBLISHED.items()}
NO_REFERENCE = ("no Docker reference yet: copy outputs/airflow/<run>/docker_reference/ "
                "of a run to outputs/docker_reference/ (README, Orchestration with Airflow)")
PACKAGES = ["pandas", "numpy", "pyarrow", "scikit-learn", "scipy", "xgboost", "shap"]
RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.~-]*$")


class RunError(Exception):
    """A problem the person running the DAG can fix; printed without a traceback."""


# ---------------------------------------------------------------- settings
def settings(env=os.environ):
    root = Path(env.get("AML_RUNS_ROOT", "/opt/runs"))
    return {
        "root": root,
        "run_dir": run_folder(root, env.get("AML_RUN_NAME", "")),
        "project": Path(env.get("AML_PROJECT_DIR", "/opt/project")),
        "reports": Path(env["AML_REPORTS_DIR"]) if env.get("AML_REPORTS_DIR") else None,
        "min_free_gb": float(env.get("AML_MIN_FREE_MEMORY_GB", "6")),
        "keep_runs": int(env.get("AML_KEEP_RUNS", "2")),
    }


def run_folder(root, name):
    """The run's folder. The name must be a plain folder name, so a run can only
    write (and delete) inside the runs folder."""
    if not RUN_NAME.match(name or "") or name in {".", ".."}:
        raise RunError(f"AML_RUN_NAME must be a plain folder name, got {name!r}")
    return Path(root) / name


# ---------------------------------------------------------------- memory
def parse_meminfo(text):
    """MemTotal and MemAvailable from /proc/meminfo, in GB."""
    values = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in {"MemTotal", "MemAvailable"}:
            values[key] = int(rest.split()[0]) / 1024 ** 2   # kB -> GB
    return values.get("MemTotal"), values.get("MemAvailable")


def cgroup_free_gb(limit_text, current_text):
    """Free memory under a cgroup v2 limit, or None when there is no limit."""
    limit = limit_text.strip()
    if not limit or limit == "max":
        return None
    return (int(limit) - int(current_text.strip())) / 1024 ** 3


def memory_gb():
    """(total, free) memory for this container, in GB."""
    total, free = parse_meminfo(Path("/proc/meminfo").read_text())
    limit, current = Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")
    if limit.exists() and current.exists():
        under_limit = cgroup_free_gb(limit.read_text(), current.read_text())
        if under_limit is not None:
            free = min(free, under_limit)
    return total, free


def peak_memory_mb():
    """Largest memory use of this process so far (Linux only)."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024   # kB -> MB


# ---------------------------------------------------------------- prepare
def runs_to_remove(runs, current, keep):
    """runs: [(name, modified_time)]. Keep the newest `keep` runs, this one included."""
    others = sorted((r for r in runs if r[0] != current), key=lambda r: r[1], reverse=True)
    return [name for name, _ in others[max(keep - 1, 0):]]


def prepare(cfg):
    project, run_dir = cfg["project"], cfg["run_dir"]
    raw = project / RAW_CSV
    if not raw.exists():
        raise RunError(f"Raw data not found: {raw}. Put {DATASET}_Trans.csv in data/raw/ibm_aml/.")
    missing = [p for p in PUBLISHED.values() if not (project / p).exists()]
    if missing:
        raise RunError("Published results to check against are missing: " + ", ".join(missing))

    total, free = memory_gb()
    print(f"Memory: {total:.1f} GB in Docker, {free:.1f} GB free (need {cfg['min_free_gb']:.1f} GB)")
    if free < cfg["min_free_gb"]:
        raise RunError(
            f"Only {free:.1f} GB of memory is free, less than the {cfg['min_free_gb']:.1f} GB "
            "this run asks for (min_free_memory_gb). Building the features needs the most. "
            "Give Docker more memory (README, Orchestration with Airflow), stop other "
            "containers, or trigger the run with a lower min_free_memory_gb.")

    root = cfg["root"]
    root.mkdir(parents=True, exist_ok=True)
    old = runs_to_remove([(p.name, p.stat().st_mtime) for p in root.iterdir() if p.is_dir()],
                         run_dir.name, cfg["keep_runs"])
    for name in old:
        print(f"Removing old run folder {name}")
        shutil.rmtree(root / name)

    (run_dir / "data").mkdir(parents=True, exist_ok=True)
    link = run_dir / "data" / "raw"
    if not link.is_symlink():
        link.symlink_to(project / "data" / "raw", target_is_directory=True)

    info = {
        "run": run_dir.name,
        "dataset": DATASET,
        "started": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "python": platform.python_version(),
        "cpus": os.cpu_count(),
        "memory_gb": round(total, 1),
        "free_memory_gb": round(free, 1),
        "raw_csv_bytes": raw.stat().st_size,
        "packages": {name: metadata.version(name) for name in PACKAGES},
    }
    write_json(run_dir / "run_info.json", info)
    print(f"Run folder {run_dir} ready. Raw data: {raw} ({raw.stat().st_size / 1e6:,.0f} MB)")
    have = all((project / p).exists() for p in REFERENCE.values())
    print("Docker reference: " + (f"{DOCKER_REFERENCE}/" if have else
                                  "none yet, so models and alerts will not be checked"))
    print("Packages: " + ", ".join(f"{k} {v}" for k, v in info["packages"].items()))


# ---------------------------------------------------------------- steps
def run_step(name, run_dir):
    """Run one pipeline step from the run folder, as `python -m <module> --dataset HI-Small`."""
    module, clear = STEPS[name]
    if not (run_dir / "run_info.json").exists():
        raise RunError(f"{run_dir} is not prepared; run the prepare task first")
    for folder in clear:   # a retry starts from an empty output folder
        target = run_dir / folder
        if target.exists():
            shutil.rmtree(target)

    os.chdir(run_dir)
    sys.argv = [module, "--dataset", DATASET]
    print(f"$ python -m {module} --dataset {DATASET}    (in {run_dir})\n", flush=True)
    started = time.time()
    runpy.run_module(module, run_name="__main__", alter_sys=True)
    stats = {"step": name, "module": module, "seconds": round(time.time() - started, 1),
             "peak_memory_mb": peak_memory_mb()}
    write_json(run_dir / "steps" / f"{name}.json", stats)
    memory = checks.gigabytes(stats["peak_memory_mb"]) or "unknown"
    print(f"\nStep {name} finished in {checks.duration(stats['seconds'])}, peak memory {memory}")
    return stats


# ---------------------------------------------------------------- reading results
def parquet_rows(paths):
    import pyarrow.parquet as pq
    return sum(pq.ParquetFile(p).metadata.num_rows for p in paths)


def laundering_count(paths):
    return sum(int(pd.read_parquet(p, columns=["is_laundering"])["is_laundering"].sum())
               for p in paths)


def ingest_counts(run_dir):
    parts = sorted((run_dir / "data" / "processed" / FOLDER / "transactions").glob("*.parquet"))
    if not parts:
        raise RunError("No Parquet files from the ingest step")
    quarantined = sum(len(pd.read_csv(p, dtype=str))
                      for p in (run_dir / "data" / "quarantine" / FOLDER).glob("*.csv"))
    return {"rows": parquet_rows(parts), "laundering": laundering_count(parts),
            "quarantined": quarantined}


def feature_value_results(reference_dir, rebuilt_dir):
    """Compare every column of the rebuilt feature files with the project's ones."""
    import pyarrow.parquet as pq
    results = []
    for split in checks.EXPECTED[DATASET]["splits"]:
        ref_path, new_path = reference_dir / f"{split}.parquet", rebuilt_dir / f"{split}.parquet"
        ref_columns = pq.read_schema(ref_path).names
        new_columns = set(pq.read_schema(new_path).names)
        missing = [c for c in ref_columns if c not in new_columns]
        comparisons = {}
        for column in ref_columns:
            if column in missing:
                continue
            comparisons[column] = checks.compare_values(
                pd.read_parquet(ref_path, columns=[column])[column],
                pd.read_parquet(new_path, columns=[column])[column])
        results.append(checks.check_feature_values(split, comparisons, missing))
    return results


def run_check(stage, run_dir, project):
    expected = checks.EXPECTED[DATASET]
    extra = {}
    if stage == "ingest":
        extra["counts"] = ingest_counts(run_dir)
        results = checks.check_ingest(extra["counts"], expected)

    elif stage == "features":
        rebuilt_dir = run_dir / "data" / "features" / FOLDER
        split_counts = {}
        for split in expected["splits"]:
            path = rebuilt_dir / f"{split}.parquet"
            split_counts[split] = {"rows": parquet_rows([path]), "laundering": laundering_count([path])}
        processed = read_json(run_dir / "checks" / "ingest.json")["counts"]
        results = checks.check_splits(split_counts, processed, expected)

        reference_dir = project / "data" / "features" / FOLDER
        have_reference = all((reference_dir / f"{s}.parquet").exists() for s in expected["splits"])
        reference_meta = (read_json(reference_dir / "metadata.json")
                          if (reference_dir / "metadata.json").exists() else None)
        results += checks.check_metadata(reference_meta, read_json(rebuilt_dir / "metadata.json"))
        if have_reference:
            print("Comparing every feature value with the project's data/features files ...", flush=True)
            results += feature_value_results(reference_dir, rebuilt_dir)
        else:
            results.append(checks.result("Feature values", checks.SKIPPED,
                                         note="no data/features folder in the project"))

    elif stage in ("models", "results"):
        compare = compare_models if stage == "models" else compare_results
        keys = ["summary"] if stage == "models" else ["tiers", "alerts", "explained", "shap"]
        if all((project / REFERENCE[k]).exists() for k in keys):
            results = compare(lambda k: pd.read_csv(project / REFERENCE[k]), run_dir)
        else:
            results = [checks.result(f"{checks.CHECK_LABELS[stage]}: Docker reference",
                                     checks.SKIPPED, note=NO_REFERENCE)]
        extra["windows"] = compare(lambda k: pd.read_csv(project / PUBLISHED[k]), run_dir)
    else:
        raise RunError(f"Unknown check {stage!r}")

    outcome = {"stage": stage, "passed": checks.passed(results), "results": results, **extra}
    write_json(run_dir / "checks" / f"{stage}.json", outcome)
    print_results(results)
    if extra.get("windows"):
        print("\nCompared with the published results trained on Windows (for information):")
        print_results([{**r, "status": checks.info_status(r["status"]), "note": checks.info_note(r["note"])}
                       for r in extra["windows"]])
    if not outcome["passed"]:
        raise RunError(f"Check {stage} failed: the rebuild differs from the published results")
    print(f"\nCheck {stage}: {checks.overall(results)}")
    return outcome


def compare_models(reference, run_dir):
    """reference(key) -> table; compares the run's model metrics with it."""
    return checks.check_models(reference("summary"), pd.read_csv(run_dir / PUBLISHED["summary"]))


def compare_results(reference, run_dir):
    """reference(key) -> table; compares the run's tiers, alerts and reasons with it."""
    def rebuilt(key):
        return pd.read_csv(run_dir / PUBLISHED[key])
    return (checks.check_tiers(reference("tiers"), rebuilt("tiers"))
            + checks.check_alerts(reference("alerts"), rebuilt("alerts"))
            + checks.check_explained(reference("explained"), rebuilt("explained"))
            + checks.check_shap_global(reference("shap"), rebuilt("shap")))


# ---------------------------------------------------------------- report
def report(cfg):
    run_dir = cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)   # also when prepare failed early
    info = read_json(run_dir / "run_info.json") if (run_dir / "run_info.json").exists() else {}
    steps = {p.stem: read_json(p) for p in sorted((run_dir / "steps").glob("*.json"))}
    done = {p.stem: read_json(p) for p in sorted((run_dir / "checks").glob("*.json"))}
    text = checks.build_report(info, steps, done)
    (run_dir / "report.md").write_text(text, encoding="utf-8")
    write_json(run_dir / "report.json", {"info": info, "steps": steps, "checks": done,
                                         "verdict": checks.verdict(done)})
    print(text)

    if cfg["reports"] is not None:
        target = cfg["reports"] / run_dir.name
        try:
            target.mkdir(parents=True, exist_ok=True)
            # copyfile copies only the contents: a Windows folder mounted into
            # Docker may refuse the permission changes copy2 would also make
            for name in ["report.md", "report.json"]:
                shutil.copyfile(run_dir / name, target / name)
            results = [k for k, path in PUBLISHED.items() if (run_dir / path).exists()]
            if results:
                (target / "docker_reference").mkdir(exist_ok=True)
            for key in results:
                shutil.copyfile(run_dir / PUBLISHED[key],
                                target / "docker_reference" / Path(PUBLISHED[key]).name)
            print(f"Report copied to outputs/airflow/{run_dir.name}/ in the project")
            if len(results) == len(PUBLISHED):
                print("This run's results are in its docker_reference/ folder there; copy them "
                      f"to {DOCKER_REFERENCE}/ to make this run the reference.")
        except OSError as error:   # the run itself is fine; only the copy failed
            print(f"Could not copy the report to {target}: {error}")

    if checks.verdict(done) == "FAILED":
        raise RunError("The run did not pass every check (see the table above)")


# ---------------------------------------------------------------- helpers
def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def print_results(results):
    width = max(len(r["check"]) for r in results)
    for r in results:
        line = f"{r['check']:<{width}}  {r['status']:<9}  published: {r['reference']}"
        if r["rebuilt"]:
            line += f"  |  rebuilt: {r['rebuilt']}"
        print(line)
        if r["note"]:
            print(f"{'':<{width}}  {'':<9}  {r['note']}")


def parser():
    p = argparse.ArgumentParser(description="Airflow tasks for the batch pipeline.")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="create the run folder and check inputs and memory")
    sub.add_parser("step", help="run one pipeline step").add_argument("name", choices=list(STEPS))
    sub.add_parser("check", help="compare a stage with the published results").add_argument(
        "stage", choices=CHECKS)
    sub.add_parser("report", help="summarise the run")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        cfg = settings()
        if args.command == "prepare":
            prepare(cfg)
        elif args.command == "step":
            run_step(args.name, cfg["run_dir"])
        elif args.command == "check":
            run_check(args.stage, cfg["run_dir"], cfg["project"])
        else:
            report(cfg)
    except RunError as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
