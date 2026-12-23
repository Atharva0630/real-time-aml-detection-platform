"""Colours, CSS, transitions and small HTML helpers for the dashboard.

The base colours are also set in .streamlit/config.toml, which Streamlit uses for its
own widgets and tables. Change a colour in both places.
"""

# Surfaces and text
BACKGROUND = "#0f172a"
SURFACE = "#172136"
BORDER = "#2a3750"
TEXT = "#e8edf5"
TEXT_SECONDARY = "#a3b0c5"
ACCENT = "#2dd4bf"
ON_ACCENT = "#06231f"

# Status colours carry risk tier and are always paired with an icon + label.
TIER_COLOR = {"High": "#f0526b", "Medium": "#cc9216", "Low": "#2fb57c"}
TIER_ICON = {"High": "▲", "Medium": "◆", "Low": "●"}

# Categorical series colours (fixed order, never cycled)
SERIES = ["#4c8fe8", "#e0703a", "#1fa98c"]
NEUTRAL = "#7c8aa3"
FAINT = "#52617c"

CSS = f"""
<style>
/* page width and spacing */
.block-container {{padding: 2.5rem 3rem 3rem; max-width: 1600px;}}
[data-testid="stHeader"] {{background: transparent;}}
h1 {{font-weight: 700; letter-spacing: -0.02em;}}
[data-testid="stMain"] h3 {{font-size: 1.1rem; font-weight: 600; padding: .6rem 0 .2rem;}}
[data-testid="stMain"] h4 {{font-size: 1rem; font-weight: 600;}}

/* sidebar: the page list looks like a menu, not like radio buttons */
.brand {{display:flex; align-items:center; gap:.6rem; margin-bottom:.4rem;}}
.brand .mark {{width:32px; height:32px; border-radius:8px; background:{ACCENT}; color:{ON_ACCENT};
        display:flex; align-items:center; justify-content:center; font-weight:700; font-size:.78rem;}}
.brand .name {{font-weight:600; font-size:1.05rem; line-height:1.2;}}
.brand .tag {{color:{TEXT_SECONDARY}; font-size:.8rem;}}
.st-key-page, .st-key-page [data-testid="stRadio"] {{width:100%;}}
.st-key-page [data-testid="stRadioGroup"] {{gap:3px;}}
.st-key-page [data-testid="stRadioGroup"] > div {{width:100%;}}
.st-key-page [data-testid="stRadioOption"] {{width:100%; padding:7px 10px; border-radius:8px;
        color:{TEXT_SECONDARY}; transition:background-color .2s ease, color .2s ease;}}
.st-key-page [data-testid="stRadioOption"] p {{color:inherit;}}
.st-key-page [data-testid="stRadioOption"] > div > div:first-child {{display:none;}}
.st-key-page [data-testid="stRadioOption"][data-hovered] {{background:{SURFACE}; color:{TEXT};}}
.st-key-page [data-testid="stRadioOption"][data-selected] {{background:rgba(45,212,191,.14); color:{ACCENT};}}
.st-key-page [data-testid="stRadioOption"][data-focus-visible] {{outline:2px solid {ACCENT}; outline-offset:-2px;}}

/* page header */
.app-header {{margin-bottom:.4rem; line-height:1.3;}}
.app-header .title {{font-size:1.75rem; font-weight:700; letter-spacing:-0.02em;}}
.app-header .sub {{color:{TEXT_SECONDARY}; font-size:.95rem;}}

/* KPI cards */
.kpi-grid {{display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:12px; margin:.5rem 0 .8rem;}}
.kpi {{border:1px solid {BORDER}; border-radius:12px; padding:14px 16px; background:{SURFACE};
      transition:border-color .2s ease, transform .2s ease;}}
.kpi:hover {{border-color:{FAINT}; transform:translateY(-2px);}}
.kpi .label {{font-size:.85rem; color:{TEXT_SECONDARY};}}
.kpi .value {{font-size:1.65rem; font-weight:600; margin-top:2px; font-variant-numeric:tabular-nums;}}
.kpi .note {{font-size:.8rem; color:{TEXT_SECONDARY}; margin-top:2px;}}

/* chart panels: st.container(key="panel_...") */
[class*="st-key-panel_"] {{background:{SURFACE}; border:1px solid {BORDER}; border-radius:12px;
      padding:14px 16px; transition:border-color .2s ease;}}
[class*="st-key-panel_"]:hover {{border-color:{FAINT};}}

/* buttons, tabs, chosen filters */
[data-testid="stMain"] button {{transition:background-color .2s ease, border-color .2s ease,
      color .2s ease, transform .1s ease;}}
[data-testid="stMain"] button:active:not(:disabled) {{transform:scale(.98);}}
[data-testid^="stBaseButton-primary"]:not(:disabled), [data-testid^="stBaseButton-primary"]:not(:disabled) p {{color:{ON_ACCENT}; font-weight:600;}}
[data-testid="stTab"] {{transition:color .2s ease;}}
[data-testid="stTabPanel"]:not([inert]) {{animation:fade .3s ease;}}
[data-testid="stMultiSelect"] [data-tag] {{background:rgba(45,212,191,.16); color:#99f6e4;}}

/* tier badge (colour + icon + label, never colour alone) */
.badge {{display:inline-flex; align-items:center; gap:.35rem; padding:2px 10px; border-radius:999px;
        font-size:.82rem; font-weight:600; border:1px solid currentColor;}}
.badge.running .dot {{animation:pulse 1.8s ease-in-out infinite;}}

/* reason list */
.reason {{border:1px solid {BORDER}; padding:10px 14px; margin:8px 0; border-radius:8px;
         background:{SURFACE}; transition:border-color .2s ease;}}
.reason:hover {{border-color:{FAINT};}}
.reason .impact {{color:{TEXT_SECONDARY}; font-size:.82rem; font-variant-numeric:tabular-nums;}}

/* small print */
.muted {{color:{TEXT_SECONDARY}; font-size:.85rem;}}
.pill {{display:inline-block; padding:1px 8px; border-radius:6px; background:rgba(163,176,197,.16);
       font-size:.8rem; margin-right:4px;}}

/* loader: an account network that draws itself */
.net {{display:flex; flex-direction:column; align-items:center; justify-content:center; gap:14px;
      min-height:300px; color:{TEXT_SECONDARY}; font-size:.9rem; animation:fade .25s ease .15s backwards;}}
.net .map {{position:relative; width:220px; height:130px;}}
.net .line {{position:absolute; left:110px; top:64px; width:80px; height:2px; transform-origin:0 50%;
      transform:rotate(var(--turn));}}
.net .line i {{display:block; height:100%; background:{ACCENT}; transform-origin:0 50%;
      animation:net-line 2.4s ease-out var(--wait) infinite backwards;}}
.net .node {{position:absolute; width:16px; height:16px; margin:-8px 0 0 -8px; border-radius:50%;
      animation:net-node 2.4s ease-out var(--wait) infinite backwards;}}
.net .hub {{position:absolute; left:110px; top:65px; width:24px; height:24px; margin:-12px 0 0 -12px;
      border-radius:50%; background:{ACCENT};}}
/* while it shows, hide what is left below it from the previous page or alert */
[class*="st-key-view_"] > :has(.net) ~ * {{display:none !important;}}

@keyframes net-line {{0%, 5% {{transform:scaleX(0); opacity:1;}} 40%, 82% {{transform:scaleX(1); opacity:1;}}
      100% {{transform:scaleX(1); opacity:0;}}}}
@keyframes net-node {{0%, 25% {{opacity:0; transform:scale(.4);}} 45%, 82% {{opacity:1; transform:none;}}
      100% {{opacity:0; transform:none;}}}}
@keyframes fade {{from {{opacity:0;}} to {{opacity:1;}}}}
@keyframes pulse {{0%, 100% {{opacity:1;}} 50% {{opacity:.3;}}}}

/* the live page refreshes every 2 seconds: do not dim the old content while it does */
.st-key-view_live_monitor [data-stale="true"] {{opacity:1 !important; transition:none !important;}}

/* no movement for people who switched animations off on their computer. Only the dashboard's
   own effects are listed: Streamlit's must keep their delays, or every refresh flickers.
   The small loader still moves, to show that the page is working */
@media (prefers-reduced-motion: reduce) {{
  [class*="st-key-view_"], [class*="st-key-view_"] .kpi, .badge .dot,
  [data-testid="stTabPanel"] {{animation:none !important;}}
  .kpi, .reason, [class*="st-key-panel_"], [data-testid="stTab"], [data-testid="stMain"] button,
  .st-key-page [data-testid="stRadioOption"] {{transition:none !important;}}
  .kpi:hover, [data-testid="stMain"] button:active {{transform:none !important;}}
}}
</style>
"""


def page_key(page):
    """Container key for a page: "Alert queue" -> "view_alert_queue"."""
    return "view_" + page.lower().replace(" ", "_")


def page_transition(page):
    """CSS that slides a page in once, when it is opened.

    Each page has its own animation name. Streamlit reuses elements between pages, and a
    browser only replays an animation when its name changes. Filters and the live panel's
    refresh keep the same name, so they do not set it off again.
    """
    key = page_key(page)
    delays = "".join(f".st-key-{key} .kpi:nth-child({i}) {{animation-delay:{i * 50}ms;}}"
                     for i in range(1, 7))
    return (f"<style>@keyframes in_{key} {{from {{opacity:0; transform:translateY(10px);}}"
            f" to {{opacity:1; transform:none;}}}}"
            f".st-key-{key} {{animation:in_{key} .35s ease-out;}}"
            f".st-key-{key} .kpi {{animation:in_{key} .35s ease-out backwards;}}{delays}</style>")


def brand():
    return ('<div class="brand"><span class="mark">AML</span><span><div class="name">AML Monitoring</div>'
            '<div class="tag">Detection and investigation</div></span></div>')


def badge(tier):
    color = TIER_COLOR.get(tier, NEUTRAL)
    icon = TIER_ICON.get(tier, "")
    return f'<span class="badge" style="color:{color}">{icon} {tier}</span>'


def status_badge(status, color, running=False):
    """Scorer status; the dot pulses while payments are being scored."""
    return (f'<span class="badge{" running" if running else ""}" style="color:{color}">'
            f'<span class="dot">●</span> {status}</span>')


def _label(text):
    """Colour the tier icon at the start of a card label."""
    for tier, icon in TIER_ICON.items():
        if text.startswith(icon):
            return f'<span style="color:{TIER_COLOR[tier]}">{icon}</span>{text[len(icon):]}'
    return text


def kpi_cards(items):
    """items: list of (label, value, note) tuples -> HTML grid of cards."""
    cards = "".join(
        f'<div class="kpi"><div class="label">{_label(label)}</div>'
        f'<div class="value">{value}</div>'
        f'<div class="note">{note or "&nbsp;"}</div></div>'
        for label, value, note in items)
    return f'<div class="kpi-grid">{cards}</div>'


def header(title, subtitle=""):
    return (f'<div class="app-header"><div class="title">{title}</div>'
            f'<div class="sub">{subtitle}</div></div>')


def network_loader(text):
    """Accounts being connected one by one, shown while account activity is read."""
    # (angle from the centre, x, y, colour)
    accounts = [(-152, 39, 28, SERIES[0]), (-28, 181, 28, SERIES[0]),
                (152, 39, 102, SERIES[0]), (28, 181, 102, TIER_COLOR["High"])]
    shapes = ""
    for i, (turn, x, y, color) in enumerate(accounts):
        wait = f"--wait:{i * 0.15:.2f}s"
        shapes += f'<div class="line" style="--turn:{turn}deg;{wait}"><i></i></div>'
        shapes += f'<div class="node" style="left:{x}px;top:{y}px;background:{color};{wait}"></div>'
    return (f'<div class="net" role="status"><div class="map">{shapes}<div class="hub"></div></div>'
            f'<div>{text}</div></div>')


def reason_item(text, impact):
    return (f'<div class="reason">{text}<br>'
            f'<span class="impact">pushes risk up by +{impact:.2f}</span></div>')
