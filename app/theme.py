"""Colours, CSS and small HTML helpers for the dashboard."""

# Status colours carry risk tier and are always paired with an icon + label.
TIER_COLOR = {"High": "#dc3c3d", "Medium": "#f18a59", "Low": "#0aac23"}
TIER_ICON = {"High": "▲", "Medium": "◆", "Low": "●"}

# Categorical series colours (fixed order, never cycled)
SERIES = ["#257de0", "#f47230", "#00b894"]
NEUTRAL = "#9c9c9c"
TEXT_SECONDARY = "#666666"

CSS = """
<style>
/* page width and spacing */
.block-container {padding-top: 3.5rem; padding-bottom: 2rem; max-width: 1400px;}
h1 {font-weight: 700; letter-spacing: -0.02em;}
h2, h3 {font-weight: 600; letter-spacing: -0.01em;}

/* header */
.app-header {display:flex; align-items:baseline; gap:.75rem; margin-bottom:.25rem; line-height:1.35; padding-top:.2rem;}
.app-header .title {font-size:1.9rem; font-weight:700; letter-spacing:-0.02em;}
.app-header .sub {color:#666; font-size:.95rem;}

/* KPI cards */
.kpi-grid {display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:12px; margin:.5rem 0 1rem;}
.kpi {border:1px solid rgba(128,128,128,.22); border-radius:12px; padding:14px 16px;
      background:rgba(128,128,128,.04);}
.kpi .label {font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; color:#808080;}
.kpi .value {font-size:1.65rem; font-weight:700; margin-top:2px; font-variant-numeric:tabular-nums;}
.kpi .note {font-size:.8rem; color:#808080; margin-top:2px;}

/* tier badge (colour + icon + label, never colour alone) */
.badge {display:inline-flex; align-items:center; gap:.35rem; padding:2px 10px; border-radius:999px;
        font-size:.82rem; font-weight:600; border:1px solid currentColor;}

/* reason list */
.reason {border-left:3px solid #257de0; padding:6px 12px; margin:6px 0; border-radius:0 8px 8px 0;
         background:rgba(37,125,224,.06);}
.reason .impact {color:#808080; font-size:.82rem; font-variant-numeric:tabular-nums;}

/* small print */
.muted {color:#808080; font-size:.85rem;}
.pill {display:inline-block; padding:1px 8px; border-radius:6px; background:rgba(128,128,128,.12);
       font-size:.8rem; margin-right:4px;}
</style>
"""


def badge(tier):
    color = TIER_COLOR.get(tier, NEUTRAL)
    icon = TIER_ICON.get(tier, "")
    return f'<span class="badge" style="color:{color}">{icon} {tier}</span>'


def kpi_cards(items):
    """items: list of (label, value, note) tuples -> HTML grid of cards."""
    cards = "".join(
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}</div>'
        f'<div class="note">{note or "&nbsp;"}</div></div>'
        for label, value, note in items)
    return f'<div class="kpi-grid">{cards}</div>'


def header(title, subtitle=""):
    return (f'<div class="app-header"><span class="title">{title}</span>'
            f'<span class="sub">{subtitle}</span></div>')


def reason_item(text, impact):
    return (f'<div class="reason">{text}<br>'
            f'<span class="impact">pushes risk up by +{impact:.2f}</span></div>')