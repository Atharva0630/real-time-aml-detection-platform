"""Tests for the Airflow pipeline: checks, task commands and the DAG's wiring (no Airflow needed)."""
import importlib.util
import json
import re
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.pipeline import batch_run, checks

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = checks.EXPECTED["HI-Small"]


def published(key):
    return pd.read_csv(ROOT / batch_run.PUBLISHED[key])


def statuses(results):
    return [r["status"] for r in results]


# ---------------------------------------------------------------- image and compose
def pins(path):
    found = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s;]+)", line)
        if m:
            found[m.group(1).lower()] = m.group(2)
    return found


def test_image_uses_the_same_versions_as_requirements():
    image, laptop = pins(ROOT / "airflow/requirements-pipeline.txt"), pins(ROOT / "requirements.txt")
    assert {"pandas", "numpy", "pyarrow", "scikit-learn", "xgboost", "shap"} <= set(image)
    for name, version in image.items():
        assert laptop.get(name) == version, f"{name}: image {version}, requirements.txt {laptop.get(name)}"


def test_compose_mounts_the_project_read_only_and_keeps_airflow_out_of_default_start():
    yaml = pytest.importorskip("yaml")
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    airflow = compose["services"]["airflow"]
    assert airflow["profiles"] == ["airflow"]
    assert "profiles" not in compose["services"]["kafka"]
    assert ".:/opt/project:ro" in airflow["volumes"]
    assert airflow["ports"] == ["127.0.0.1:8080:8080"]
    assert airflow["environment"]["AML_PROJECT_DIR"] == "/opt/project"


# ---------------------------------------------------------------- value comparison
def test_compare_values_numbers():
    a = pd.Series([1.0, 2.0, np.nan, 4.0])
    assert checks.compare_values(a, a.copy())["exact"] == 0
    tiny = checks.compare_values(a, a + 1e-12)
    assert tiny["exact"] == 0
    small = checks.compare_values(a, pd.Series([1.0, 2.0 + 1e-8, np.nan, 4.0]))
    assert (small["exact"], small["loose"]) == (1, 0)
    big = checks.compare_values(a, pd.Series([1.0, 2.5, 3.0, 4.0]))
    assert (big["exact"], big["loose"]) == (2, 2)          # 2.5 and a value where NaN was
    assert big["max_abs_diff"] == pytest.approx(0.5)


def test_compare_values_text_dates_categories_and_lengths():
    text = pd.Series(["a", "b", None])
    assert checks.compare_values(text, text.copy())["exact"] == 0
    assert checks.compare_values(text, pd.Series(["a", "c", None]))["exact"] == 1
    dates = pd.Series(pd.to_datetime(["2022-09-01 10:00", "2022-09-02 11:00"]))
    assert checks.compare_values(dates, dates.copy())["exact"] == 0
    assert checks.compare_values(dates, dates + pd.Timedelta(minutes=1))["exact"] == 2
    cats = pd.Series(["ACH", "Wire"], dtype="category")
    other = pd.Series(["ACH", "Cash"], dtype=pd.CategoricalDtype(["Cash", "ACH"]))
    assert checks.compare_values(cats, other)["exact"] == 1
    assert checks.compare_values(pd.Series([True, False]), pd.Series([True, False]))["exact"] == 0
    assert checks.compare_values(text, text.iloc[:2])["note"] == "lengths differ"


def test_feature_values_status():
    same = {"x": {"n": 10, "exact": 0, "loose": 0, "max_abs_diff": 0.0}}
    close = {"x": {"n": 10, "exact": 2, "loose": 0, "max_abs_diff": 1e-8}}
    far = {"x": {"n": 10, "exact": 2, "loose": 1, "max_abs_diff": 0.3}}
    assert checks.check_feature_values("test", same)["status"] == checks.SAME
    assert checks.check_feature_values("test", close)["status"] == checks.CLOSE
    assert checks.check_feature_values("test", far)["status"] == checks.DIFFERENT
    assert checks.check_feature_values("test", same, ["y"])["status"] == checks.DIFFERENT


# ---------------------------------------------------------------- data checks
def test_ingest_and_split_counts():
    good = {"rows": EXPECTED["rows"], "laundering": EXPECTED["laundering"], "quarantined": 0}
    assert statuses(checks.check_ingest(good, EXPECTED)) == [checks.SAME]
    assert statuses(checks.check_ingest({**good, "rows": good["rows"] - 1}, EXPECTED)) == [checks.DIFFERENT]

    splits = {k: dict(v) for k, v in EXPECTED["splits"].items()}
    results = checks.check_splits(splits, good, EXPECTED)
    assert statuses(results) == [checks.SAME] * 4
    assert results[-1]["rebuilt"] == "1,108 rows, 655 laundering"
    splits["val"]["laundering"] += 1
    assert statuses(checks.check_splits(splits, good, EXPECTED)) == [
        checks.SAME, checks.DIFFERENT, checks.SAME, checks.DIFFERENT]


def test_metadata():
    meta = {"feature_columns": ["a", "b"], "usd_per_unit": {"Euro": 1.17, "Yen": 0.0095}}
    assert checks.check_metadata(None, meta)[0]["status"] == checks.SKIPPED
    assert checks.check_metadata(meta, meta)[0]["status"] == checks.SAME
    shifted = {**meta, "usd_per_unit": {"Euro": 1.17 * (1 + 1e-7), "Yen": 0.0095}}
    assert checks.check_metadata(meta, shifted)[0]["status"] == checks.CLOSE
    assert checks.check_metadata(meta, {**meta, "feature_columns": ["a"]})[0]["status"] == checks.DIFFERENT


# ---------------------------------------------------------------- model and result checks
def test_models_against_the_published_summary():
    ref = published("summary")
    assert set(statuses(checks.check_models(ref, ref.copy()))) == {checks.SAME}

    slightly = ref.copy()
    slightly.loc[1, "pr_auc"] += 0.003
    slightly.loc[1, "flagged_transactions"] += 2
    assert statuses(checks.check_models(ref, slightly))[1] == checks.CLOSE

    worse = ref.copy()
    worse.loc[1, "recall"] -= 0.05
    assert statuses(checks.check_models(ref, worse))[1] == checks.DIFFERENT
    assert checks.DIFFERENT in statuses(checks.check_models(ref, ref.iloc[:3]))
    other_test_set = ref.copy()
    other_test_set["total_transactions"] += 1
    assert set(statuses(checks.check_models(ref, other_test_set))) == {checks.DIFFERENT}


def test_tiers():
    ref = published("tiers")
    assert set(statuses(checks.check_tiers(ref, ref.copy()))) == {checks.SAME}
    near = ref.copy()
    near.loc[near["tier"] == "High", "laundering"] += 3
    assert statuses(checks.check_tiers(ref, near))[0] == checks.CLOSE
    far = ref.copy()
    far.loc[far["tier"] == "High", "transactions"] += 100
    assert statuses(checks.check_tiers(ref, far))[0] == checks.DIFFERENT


def test_alert_queue():
    ref = published("alerts")
    assert statuses(checks.check_alerts(ref, ref.copy())) == [checks.SAME, checks.SAME]

    # 1% of alerts missing and one tier changed: close
    near = ref.drop(ref.sample(frac=0.01, random_state=1).index).reset_index(drop=True)
    near.loc[0, "risk_tier"] = "Medium" if near.loc[0, "risk_tier"] == "High" else "High"
    near.loc[1, "reason_1_feature"] = "something_else"
    result = checks.check_alerts(ref, near)
    assert statuses(result) == [checks.CLOSE, checks.CLOSE]
    assert "99.0% of the published alerts" in result[0]["note"]

    # 5% missing: different
    far = ref.drop(ref.sample(frac=0.05, random_state=1).index)
    assert statuses(checks.check_alerts(ref, far))[0] == checks.DIFFERENT

    # same alerts, scores moved a little: close, not same
    moved = ref.copy()
    moved["model_score"] += 1e-6
    assert statuses(checks.check_alerts(ref, moved))[0] == checks.CLOSE


def test_explained_alerts_and_shap():
    explained = published("explained")
    assert statuses(checks.check_explained(explained, explained.copy())) == [checks.SAME]
    assert statuses(checks.check_explained(explained, explained.iloc[:500])) == [checks.DIFFERENT]

    shap = published("shap")
    assert statuses(checks.check_shap_global(shap, shap.copy())) == [checks.SAME]
    nudged = shap.copy()
    nudged["mean_abs_shap"] *= 1.001
    assert statuses(checks.check_shap_global(shap, nudged)) == [checks.CLOSE]
    assert statuses(checks.check_shap_global(shap, shap.iloc[:-1])) == [checks.DIFFERENT]


# ---------------------------------------------------------------- report
def stage(passed=True, status=checks.SAME):
    return {"passed": passed, "results": [checks.result("x", status, "1", "1")]}


def test_verdict_and_report():
    all_same = {s: stage() for s in checks.CHECK_LABELS}
    assert checks.verdict(all_same) == "PASSED (same results)"
    assert checks.verdict({**all_same, "models": stage(status=checks.CLOSE)}) == "PASSED (small differences)"
    assert checks.verdict({**all_same, "models": stage(False, checks.DIFFERENT)}) == "FAILED"
    assert checks.verdict({s: stage() for s in ["ingest", "features"]}) == "FAILED"   # not every check ran
    assert checks.verdict({**all_same, "results": stage(status=checks.SKIPPED)}) == (
        "PASSED (some checks skipped)")
    assert [checks.info_status(x) for x in [checks.SAME, checks.CLOSE, checks.DIFFERENT]] == [
        "same", "close", "differs"]
    assert checks.info_note("recall differs by 0.0366 (tolerance 0.01)") == "recall differs by 0.0366"
    assert checks.info_note("83.9% of the published alerts were rebuilt (needed 98.0%); 90.1% of "
                            "those") == "83.9% of the published alerts were rebuilt; 90.1% of those"
    assert checks.info_note("more than 2.0% apart") == ""

    assert "prepare task did not finish" in checks.build_report({}, {}, {})
    info = {"run": "manual__x", "started": "2026-12-22 10:00", "python": "3.13.1", "cpus": 12,
            "free_memory_gb": 10.5, "packages": {"pandas": "3.1.2"}}
    steps = {"ingest": {"seconds": 65, "peak_memory_mb": 1536}, "features": {"seconds": 30}}
    text = checks.build_report(info, steps, {"ingest": all_same["ingest"]})
    assert text.startswith("# Airflow rebuild of the batch pipeline: FAILED")
    assert "| CSV to Parquet | 1 min 05 s | 1.5 GB |" in text
    assert "| Train models | not run | |" in text
    assert "| Models | not run |" in text
    assert "**1 min 35 s**" in text


# ---------------------------------------------------------------- task helpers
def test_memory_parsing():
    meminfo = "MemTotal:       12582912 kB\nMemFree: 1 kB\nMemAvailable:   10485760 kB\n"
    assert batch_run.parse_meminfo(meminfo) == (12.0, 10.0)
    assert batch_run.cgroup_free_gb("max\n", "123") is None
    assert batch_run.cgroup_free_gb(str(8 * 1024 ** 3), str(2 * 1024 ** 3)) == 6.0


def test_run_folder_names(tmp_path):
    assert batch_run.run_folder(tmp_path, "manual__2026-12-22T101500.123_0000") == (
        tmp_path / "manual__2026-12-22T101500.123_0000")
    for bad in ["", "..", "../x", "a/b", "/etc", "a b"]:
        with pytest.raises(batch_run.RunError):
            batch_run.run_folder(tmp_path, bad)


def test_old_runs_are_removed_newest_kept():
    runs = [("a", 1), ("b", 3), ("c", 2), ("now", 0)]
    assert batch_run.runs_to_remove(runs, "now", keep=2) == ["c", "a"]
    assert batch_run.runs_to_remove(runs, "now", keep=1) == ["b", "c", "a"]
    assert batch_run.runs_to_remove(runs, "now", keep=10) == []


def test_run_step_runs_the_module_in_the_run_folder(tmp_path, monkeypatch):
    package = tmp_path / "fakepkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "step.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "if __name__ == '__main__':\n"
        "    Path('done.txt').write_text(' '.join(sys.argv[1:]))\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(batch_run.STEPS, "fake", ("fakepkg.step", ["data/old"]))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", list(sys.argv))

    run_dir = tmp_path / "runs" / "r1"
    with pytest.raises(batch_run.RunError):           # not prepared yet
        batch_run.run_step("fake", run_dir)
    (run_dir / "data" / "old").mkdir(parents=True)
    (run_dir / "data" / "old" / "stale.parquet").write_text("x")
    (run_dir / "run_info.json").write_text("{}")

    stats = batch_run.run_step("fake", run_dir)
    assert (run_dir / "done.txt").read_text() == "--dataset HI-Small"
    assert not (run_dir / "data" / "old").exists()
    saved = json.loads((run_dir / "steps" / "fake.json").read_text())
    assert saved["module"] == "fakepkg.step" and saved["seconds"] == stats["seconds"]


def copy_files(folder, targets):
    """Copy the published result files to folder/<target> for each key."""
    for key, path in batch_run.PUBLISHED.items():
        (folder / targets[key]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / path, folder / targets[key])


def make_project(tmp_path, reference=True):
    """A project folder with the published results and, optionally, a Docker reference
    (here a copy of the published files, so an identical run matches both)."""
    project = tmp_path / "project"
    copy_files(project, batch_run.PUBLISHED)
    if reference:
        copy_files(project, batch_run.REFERENCE)
    return project


def test_model_and_result_checks_against_the_docker_reference(tmp_path):
    project, run_dir = make_project(tmp_path), tmp_path / "r1"
    copy_files(run_dir, batch_run.PUBLISHED)
    for name in ["models", "results"]:
        outcome = batch_run.run_check(name, run_dir, project)
        assert outcome["passed"] and checks.overall(outcome["results"]) == checks.SAME
        assert checks.overall(outcome["windows"]) == checks.SAME
        assert (run_dir / "checks" / f"{name}.json").exists()

    # the Docker reference decides; a different Windows result is only shown
    summary = pd.read_csv(project / batch_run.PUBLISHED["summary"])
    summary.loc[1, "pr_auc"] -= 0.05
    summary.to_csv(project / batch_run.PUBLISHED["summary"], index=False)
    outcome = batch_run.run_check("models", run_dir, project)
    assert outcome["passed"] and checks.DIFFERENT in statuses(outcome["windows"])

    alerts = pd.read_csv(run_dir / batch_run.PUBLISHED["alerts"])
    alerts.iloc[: len(alerts) // 2].to_csv(run_dir / batch_run.PUBLISHED["alerts"], index=False)
    with pytest.raises(batch_run.RunError):
        batch_run.run_check("results", run_dir, project)
    assert json.loads((run_dir / "checks" / "results.json").read_text())["passed"] is False


def test_without_a_docker_reference_models_are_skipped_not_failed(tmp_path):
    project, run_dir = make_project(tmp_path, reference=False), tmp_path / "r1"
    copy_files(run_dir, batch_run.PUBLISHED)
    for name in ["models", "results"]:
        outcome = batch_run.run_check(name, run_dir, project)
        assert outcome["passed"] and statuses(outcome["results"]) == [checks.SKIPPED]
        assert "docker_reference" in outcome["results"][0]["note"]
        assert outcome["windows"]                      # still compared, for information


def test_report_writes_summary_and_fails_when_checks_are_missing(tmp_path):
    project, run_dir, reports = make_project(tmp_path), tmp_path / "runs" / "r1", tmp_path / "reports"
    copy_files(run_dir, batch_run.PUBLISHED)
    (run_dir / "run_info.json").write_text(json.dumps(
        {"run": "r1", "started": "2026-12-22 10:00", "python": "3.13.1", "cpus": 12,
         "free_memory_gb": 10.0, "packages": {}}))
    cfg = {"run_dir": run_dir, "reports": reports}
    for name in ["models", "results"]:
        batch_run.run_check(name, run_dir, project)
    with pytest.raises(batch_run.RunError):           # ingest and features never ran
        batch_run.report(cfg)
    text = (run_dir / "report.md").read_text()
    assert "FAILED" in text and "Compared with the published results (trained on Windows)" in text
    assert (reports / "r1" / "report.md").exists()
    copied = sorted(p.name for p in (reports / "r1" / "docker_reference").iterdir())
    assert copied == sorted(Path(p).name for p in batch_run.REFERENCE.values())

    for name in ["ingest", "features"]:
        batch_run.write_json(run_dir / "checks" / f"{name}.json", stage())
    batch_run.report(cfg)
    assert json.loads((run_dir / "report.json").read_text())["verdict"] == "PASSED (same results)"


def test_ingest_and_feature_checks_on_small_parquet_files(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    expected = {"rows": 6, "laundering": 2, "quarantined": 0,
                "excluded": {"rows": 1, "laundering": 0},
                "splits": {"train": {"rows": 3, "laundering": 1}, "val": {"rows": 1, "laundering": 0},
                           "test": {"rows": 1, "laundering": 1}}}
    monkeypatch.setitem(checks.EXPECTED, "HI-Small", expected)
    run_dir, project = tmp_path / "run", tmp_path / "project"

    parts = run_dir / "data/processed/hi_small/transactions"
    parts.mkdir(parents=True)
    pd.DataFrame({"is_laundering": [1, 0, 0]}).to_parquet(parts / "part-00000.parquet")
    pd.DataFrame({"is_laundering": [1, 0, 0]}).to_parquet(parts / "part-00001.parquet")
    (run_dir / "data/quarantine/hi_small").mkdir(parents=True)
    assert batch_run.run_check("ingest", run_dir, project)["passed"]

    labels = {"train": [1, 0, 0], "val": [0], "test": [1]}
    meta = {"feature_columns": ["amount"], "usd_per_unit": {"Euro": 1.17}}
    for folder in [run_dir, project]:
        features = folder / "data/features/hi_small"
        features.mkdir(parents=True)
        (features / "metadata.json").write_text(json.dumps(meta))
        for split, y in labels.items():
            pd.DataFrame({"txn_id": [f"t{i}" for i in range(len(y))], "amount": np.arange(len(y)) + 0.5,
                          "is_laundering": y}).to_parquet(features / f"{split}.parquet")
    outcome = batch_run.run_check("features", run_dir, project)
    assert outcome["passed"] and checks.overall(outcome["results"]) == checks.SAME

    pd.DataFrame({"txn_id": ["t0"], "amount": [9.0], "is_laundering": [1]}).to_parquet(
        run_dir / "data/features/hi_small/test.parquet")
    with pytest.raises(batch_run.RunError):
        batch_run.run_check("features", run_dir, project)


# ---------------------------------------------------------------- the DAG file
class FakeDAG:
    current = None

    def __init__(self, dag_id, **kwargs):
        self.dag_id, self.kwargs, self.tasks = dag_id, kwargs, []

    def __enter__(self):
        FakeDAG.current = self
        return self

    def __exit__(self, *exc):
        FakeDAG.current = None


class FakeBashOperator:
    def __init__(self, task_id, bash_command, **kwargs):
        self.task_id, self.bash_command, self.kwargs, self.downstream = task_id, bash_command, kwargs, []
        FakeDAG.current.tasks.append(self)

    def __rshift__(self, other):
        self.downstream.append(other)
        return other


def load_dag(monkeypatch):
    """Import the DAG file with stand-ins for the few Airflow names it uses."""
    sdk = types.ModuleType("airflow.sdk")
    sdk.DAG = FakeDAG
    sdk.Param = lambda default, **kwargs: {"default": default, **kwargs}
    bash = types.ModuleType("airflow.providers.standard.operators.bash")
    bash.BashOperator = FakeBashOperator
    pendulum = types.ModuleType("pendulum")
    pendulum.datetime = lambda *args, **kwargs: (args, kwargs)
    names = ["airflow", "airflow.providers", "airflow.providers.standard",
             "airflow.providers.standard.operators"]
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "airflow.sdk", sdk)
    monkeypatch.setitem(sys.modules, "airflow.providers.standard.operators.bash", bash)
    monkeypatch.setitem(sys.modules, "pendulum", pendulum)
    spec = importlib.util.spec_from_file_location("aml_batch_pipeline",
                                                  ROOT / "airflow/dags/aml_batch_pipeline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.dag


def test_dag_runs_every_step_and_check_in_order(monkeypatch):
    dag = load_dag(monkeypatch)
    assert dag.dag_id == "aml_batch_pipeline"
    assert dag.kwargs["schedule"] is None and dag.kwargs["max_active_runs"] == 1
    ids = [t.task_id for t in dag.tasks]
    assert ids == ["prepare", "ingest", "check_ingest", "features", "check_features", "train",
                   "check_models", "explain", "score", "check_results", "report"]
    for upstream, downstream in zip(dag.tasks, dag.tasks[1:]):
        assert upstream.downstream == [downstream]
    assert [t for t in ids if t in batch_run.STEPS] == list(batch_run.STEPS)
    assert [t.removeprefix("check_") for t in ids if t.startswith("check_")] == batch_run.CHECKS
    assert dag.tasks[-1].kwargs["trigger_rule"] == "all_done"


def test_dag_commands_are_valid_task_commands(monkeypatch):
    dag = load_dag(monkeypatch)
    for t in dag.tasks:
        command = t.bash_command
        assert command.startswith('PYTHONPATH="$AML_PROJECT_DIR" exec "$AML_PIPELINE_PYTHON" '
                                  "-m src.pipeline.batch_run ")
        batch_run.parser().parse_args(command.split("batch_run ", 1)[1].split())
        env = t.kwargs["env"]
        assert "run_id" in env["AML_RUN_NAME"] and t.kwargs["append_env"] is True
        for name in re.findall(r"params\.(\w+)", " ".join(env.values())):
            assert name in dag.kwargs["params"]
