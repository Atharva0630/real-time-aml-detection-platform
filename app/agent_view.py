"""Display helpers for the AI investigation tab (Streamlit-free, testable)."""

import json
from pathlib import Path

from app.theme import TIER_COLOR

REC_STYLE = {"escalate": (TIER_COLOR["High"], "▲", "Escalate"),
             "monitor": (TIER_COLOR["Medium"], "◆", "Monitor"),
             "close": (TIER_COLOR["Low"], "●", "Close")}


def report_path(root, dataset, alert_id):
    folder = dataset.lower().replace("-", "_")
    return Path(root) / "outputs" / "agent" / folder / f"{alert_id}.json"


def load_saved(root, dataset, alert_id):
    path = report_path(root, dataset, alert_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def recommendation_badge(rec, confidence):
    color, icon, label = REC_STYLE.get(rec, ("#9c9c9c", "?", str(rec).title()))
    return (f'<span class="badge" style="color:{color}">{icon} AI suggests: {label}</span>'
            f'&nbsp;<span class="pill">confidence: {confidence}</span>')


def evidence_chips(txn_ids):
    return " ".join(f'<span class="pill">{t}</span>' for t in txn_ids) or '<span class="muted">none</span>'


def fact_check_message(fc, cc=None):
    """(level, text) where level is 'success' or 'warning'. cc = the consistency check, if any."""
    contradictions = (cc or {}).get("issues", [])
    if fc.get("grounded") and not contradictions:
        text = (f"Fact check passed: {fc.get('cited_txn_ids', 0)} transaction IDs and "
                f"{fc.get('amounts_checked', 0)} amounts all match the data the agent saw.")
        if cc is not None:
            text += " No claims contradict the tools' verdicts."
        return "success", text
    problems = []
    if fc.get("unknown_txn_ids"):
        problems.append(f"unknown transaction IDs {', '.join(fc['unknown_txn_ids'])}")
    if fc.get("unknown_accounts"):
        problems.append(f"unknown accounts {', '.join(fc['unknown_accounts'])}")
    if fc.get("unsupported_amounts"):
        problems.append("amounts not found in the data: "
                        + ", ".join(f"${a:,.2f}" for a in fc["unsupported_amounts"]))
    problems += contradictions
    return "warning", "Fact check found issues - treat these parts with caution: " + "; ".join(problems)


def case_note(result):
    """Short text to paste into the case notes."""
    r = result["report"]
    lines = [f"[AI assistant, {result.get('model', '')}] Suggests {r['recommendation'].upper()} "
             f"(confidence {r['confidence']}).", r["summary"]]
    for p in r.get("patterns", []):
        lines.append(f"- {p['pattern']}: {', '.join(p.get('evidence_txn_ids', []))}")
    if (not result["fact_check"].get("grounded")
            or not result.get("consistency_check", {}).get("consistent", True)):
        lines.append("(Fact check flagged issues - verify before relying on this.)")
    return "\n".join(lines)