"""
Vega-Lite chart specs for the dashboard (rendered with st.vega_lite_chart).

Built as plain dictionaries so they can be unit-tested without a browser.
Every chart has tooltips; tier colours always come with a legend/label.
"""

from app.theme import FAINT, NEUTRAL, SERIES, SURFACE, TEXT, TEXT_SECONDARY, TIER_COLOR

# Alerts are only ever High or Medium, so Low would be an unused legend entry
TIER_SCALE = {"domain": ["High", "Medium"], "range": [TIER_COLOR["High"], TIER_COLOR["Medium"]]}
AXIS = {"grid": True, "gridColor": FAINT, "gridOpacity": 0.35, "domain": False, "tickSize": 0,
        "labelColor": TEXT_SECONDARY, "titleColor": TEXT_SECONDARY,
        "labelPadding": 6, "titlePadding": 10}


def _records(df):
    out = df.copy()
    for col in out.columns:
        if str(out[col].dtype).startswith("datetime"):
            out[col] = out[col].dt.strftime("%Y-%m-%dT%H:%M:%S")
        elif out[col].dtype == object or str(out[col].dtype).startswith(("string", "category")):
            out[col] = out[col].astype(str)
    return out.to_dict(orient="records")


def alerts_over_time(per_hour):
    """Stacked bars: alerts per hour, by tier."""
    return {
        "data": {"values": _records(per_hour)},
        "mark": {"type": "bar", "cornerRadiusTopLeft": 2, "cornerRadiusTopRight": 2,
                 "stroke": SURFACE, "strokeWidth": 0.5},
        "encoding": {
            # the time unit makes each bar one hour wide; without it bars are thin lines
            "x": {"field": "hour", "type": "temporal", "timeUnit": "yearmonthdatehours", "title": None,
                  "axis": {**AXIS, "grid": False, "format": "%d %b %H:%M"}},
            "y": {"field": "alerts", "type": "quantitative", "title": "Alerts", "axis": AXIS},
            "color": {"field": "risk_tier", "type": "nominal", "title": "Tier",
                      "scale": TIER_SCALE, "legend": {"orient": "top"}},
            "order": {"field": "risk_tier", "sort": "descending"},
            "tooltip": [{"field": "hour", "type": "temporal", "title": "Hour",
                         "format": "%d %b %H:00"},
                        {"field": "risk_tier", "title": "Tier"},
                        {"field": "alerts", "title": "Alerts"}],
        },
        "height": 260,
    }


def horizontal_bars(df, category, value, title=None, color=SERIES[0], value_format=",.0f", ticks=6):
    """Simple ranked horizontal bars with value labels."""
    top = float(df[value].max()) if len(df) else 0
    room = {"scale": {"domain": [0, top * 1.12], "nice": False}} if top > 0 else {}    # for the labels
    base = {"y": {"field": category, "type": "nominal", "sort": "-x", "title": None,
                  "axis": {**AXIS, "grid": False, "labelLimit": 320}},
            "x": {"field": value, "type": "quantitative", "title": title,
                  "axis": {**AXIS, "tickCount": ticks}, **room}}
    return {
        "data": {"values": _records(df)},
        "layer": [
            {"mark": {"type": "bar", "color": color, "cornerRadiusEnd": 4, "height": {"band": 0.7}},
             "encoding": {**base, "tooltip": [{"field": category, "title": category.replace("_", " ")},
                                               {"field": value, "format": value_format,
                                                "title": value.replace("_", " ")}]}},
            {"mark": {"type": "text", "align": "left", "dx": 4, "color": TEXT_SECONDARY},
             "encoding": {**base, "text": {"field": value, "format": value_format}}},
        ],
        "height": {"step": 28},
    }


def tier_by_format(alerts_by_fmt):
    """Grouped counts: alerts per payment format, stacked by tier."""
    long = (alerts_by_fmt.reset_index()
            .melt(id_vars="payment_format", var_name="risk_tier", value_name="alerts"))
    long = long[long["alerts"] > 0]
    return {
        "data": {"values": _records(long)},
        "mark": {"type": "bar", "cornerRadiusEnd": 3, "stroke": SURFACE, "strokeWidth": 1},
        "encoding": {
            "y": {"field": "payment_format", "type": "nominal", "sort": "-x", "title": None,
                  "axis": {**AXIS, "grid": False}},
            "x": {"field": "alerts", "type": "quantitative", "title": "Alerts",
                  "axis": {**AXIS, "tickCount": 6}},
            "color": {"field": "risk_tier", "type": "nominal", "title": "Tier",
                      "scale": TIER_SCALE, "legend": {"orient": "top"}},
            "tooltip": [{"field": "payment_format", "title": "Payment format"},
                        {"field": "risk_tier", "title": "Tier"},
                        {"field": "alerts", "title": "Alerts", "format": ","}],
        },
        "height": {"step": 30},
    }


def reason_impacts(reasons):
    """Horizontal bars of each reason's SHAP impact for one alert."""
    return horizontal_bars(reasons, "reason", "impact", title="Impact on risk (log-odds)",
                           color=TIER_COLOR["High"], value_format="+.2f")


def network(nodes, links, eval_mode=False):
    """Account network: lines for money flows, circles for accounts."""
    link_color = {"condition": {"test": "datum.is_alert_pair", "value": TIER_COLOR["High"]},
                  "value": FAINT}
    link_tooltip = [{"field": "from_account_id", "title": "From"},
                    {"field": "to_account_id", "title": "To"},
                    {"field": "transactions", "title": "Transactions"},
                    {"field": "total_usd", "title": "Total USD", "format": "$,.0f"},
                    {"field": "first", "title": "First", "type": "temporal", "format": "%d %b %H:%M"},
                    {"field": "last", "title": "Last", "type": "temporal", "format": "%d %b %H:%M"},
                    {"field": "loop", "title": "Money also flows back"}]
    if eval_mode:
        link_tooltip.append({"field": "laundering", "title": "Laundering transactions (eval)"})
    role_scale = {"domain": ["Sender", "Receiver", "Sender = Receiver", "Shared counterparty",
                             "Sender's counterparty", "Receiver's counterparty"],
                  "range": [SERIES[0], SERIES[1], SERIES[0], SERIES[2], NEUTRAL, NEUTRAL]}
    xy = {"x": {"field": "x", "type": "quantitative", "axis": None,
                "scale": {"domain": [-2.4, 2.4]}},
          "y": {"field": "y", "type": "quantitative", "axis": None,
                "scale": {"domain": [-2.0, 2.0]}}}
    return {
        "layer": [
            {"data": {"values": _records(links)},
             "mark": {"type": "rule", "strokeCap": "round"},
             "encoding": {**xy,
                          "x2": {"field": "x2"}, "y2": {"field": "y2"},
                          "color": link_color,
                          "strokeWidth": {"field": "transactions", "type": "quantitative",
                                          "scale": {"range": [1.5, 6]}, "legend": None},
                          "strokeDash": {"condition": {"test": "datum.loop", "value": [5, 3]},
                                         "value": [1, 0]},
                          "opacity": {"value": 0.75},
                          "tooltip": link_tooltip}},
            {"data": {"values": _records(nodes)},
             "mark": {"type": "circle", "stroke": SURFACE, "strokeWidth": 2, "opacity": 1},
             "encoding": {**xy,
                          "size": {"field": "connections", "type": "quantitative",
                                   "scale": {"range": [140, 700]}, "legend": None},
                          "color": {"field": "role", "type": "nominal", "title": "Account",
                                    "scale": role_scale, "legend": {"orient": "bottom", "columns": 3}},
                          "tooltip": [{"field": "account", "title": "Account"},
                                      {"field": "role", "title": "Role"},
                                      {"field": "connections", "title": "Links shown"}]}},
            {"data": {"values": _records(nodes[nodes["role"].isin(
                ["Sender", "Receiver", "Sender = Receiver"])])},
             "mark": {"type": "text", "dy": -18, "fontWeight": "bold", "fontSize": 11,
                      "color": TEXT},
             "encoding": {**xy, "text": {"field": "role"}}},
        ],
        "height": 420,
    }


def timeline(rows, alert_txn_id):
    """Account's money in/out over time; the alert transaction is ringed."""
    data = rows.assign(is_alert=rows["txn_id"] == alert_txn_id)
    enc = {"x": {"field": "timestamp", "type": "temporal", "title": None,
                 "axis": {**AXIS, "grid": False, "format": "%d %b %H:%M"}},
           "y": {"field": "amount_usd", "type": "quantitative", "title": "Amount (USD, log scale)",
                 "scale": {"type": "log"}, "axis": AXIS}}
    return {
        "data": {"values": _records(data)},
        "layer": [
            {"mark": {"type": "point", "filled": True, "size": 70, "stroke": SURFACE, "strokeWidth": 1},
             "encoding": {**enc,
                          "color": {"field": "direction", "type": "nominal", "title": None,
                                    "scale": {"domain": ["Paid out", "Received", "Self-transfer"],
                                              "range": [SERIES[0], SERIES[1], NEUTRAL]},
                                    "legend": {"orient": "top"}},
                          "shape": {"field": "direction", "type": "nominal", "legend": None},
                          "tooltip": [{"field": "timestamp", "type": "temporal", "title": "Time",
                                       "format": "%d %b %H:%M"},
                                      {"field": "direction", "title": "Direction"},
                                      {"field": "counterparty", "title": "Counterparty"},
                                      {"field": "amount_usd", "title": "Amount", "format": "$,.2f"},
                                      {"field": "payment_format", "title": "Format"}]}},
            {"transform": [{"filter": "datum.is_alert"}],
             "mark": {"type": "point", "size": 420, "strokeWidth": 2.5, "filled": False,
                      "color": TIER_COLOR["High"]},
             "encoding": enc},
        ],
        "height": 260,
    }


def budget_curve(curve, marks=(0.1, 1.0)):
    """Laundering caught vs share of transactions reviewed."""
    return {
        "data": {"values": _records(curve)},
        "layer": [
            {"mark": {"type": "line", "strokeWidth": 2, "color": SERIES[0]},
             "encoding": {
                 "x": {"field": "reviewed_%", "type": "quantitative",
                       "title": "Transactions reviewed (% of all, highest risk first)", "axis": AXIS},
                 "y": {"field": "laundering_caught_%", "type": "quantitative",
                       "title": "Laundering caught (%)", "scale": {"domain": [0, 100]}, "axis": AXIS},
                 "tooltip": [{"field": "reviewed_%", "title": "Reviewed %", "format": ".2f"},
                             {"field": "alerts", "title": "Alerts", "format": ","},
                             {"field": "laundering_caught_%", "title": "Caught %", "format": ".1f"}]}},
            {"data": {"values": [{"x": m, "label": f"{m:g}% budget"} for m in marks]},
             "mark": {"type": "rule", "strokeDash": [4, 4], "color": NEUTRAL},
             "encoding": {"x": {"field": "x", "type": "quantitative"},
                          "tooltip": [{"field": "label", "title": "Marker"}]}},
        ],
        "height": 300,
    }


def calibration(table):
    """Predicted probability vs actual rate; points on the diagonal = well calibrated."""
    return {
        "layer": [
            {"data": {"values": [{"p": 0, "a": 0}, {"p": 1, "a": 1}]},
             "mark": {"type": "line", "strokeDash": [4, 4], "color": NEUTRAL},
             "encoding": {"x": {"field": "p", "type": "quantitative"},
                          "y": {"field": "a", "type": "quantitative"}}},
            {"data": {"values": _records(table)},
             "mark": {"type": "point", "filled": True, "color": SERIES[0], "stroke": SURFACE,
                      "strokeWidth": 2},
             "encoding": {
                 "x": {"field": "avg_est_probability", "type": "quantitative",
                       "title": "Estimated probability", "scale": {"domain": [0, 1]}, "axis": AXIS},
                 "y": {"field": "actual_laundering_rate", "type": "quantitative",
                       "title": "Actual laundering rate", "scale": {"domain": [0, 1]}, "axis": AXIS},
                 "size": {"field": "transactions", "type": "quantitative", "scale": {"type": "log",
                          "range": [60, 600]}, "legend": None},
                 "tooltip": [{"field": "probability_band", "title": "Band"},
                             {"field": "transactions", "title": "Transactions", "format": ","},
                             {"field": "avg_est_probability", "title": "Estimated", "format": ".1%"},
                             {"field": "actual_laundering_rate", "title": "Actual", "format": ".1%"}]}},
        ],
        "height": 300,
    }