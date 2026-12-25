"""The "Import data" page: upload a CSV, match its columns, clean it, see what happened."""

import pandas as pd
import streamlit as st

from app import theme
from src.ingestion import import_data as imp

NOT_IN_FILE = "(not in the file)"
REASON_TEXT = {
    "invalid_timestamp": "Date or time could not be read", "missing_bank": "Bank is missing",
    "missing_account": "Account is missing", "invalid_amount": "Amount is missing, unclear or not above zero",
    "missing_currency": "Currency is missing", "invalid_label": "Label is not 1/0 or yes/no",
}
PART_TEXT = {"train": "Training", "val": "Validation", "test": "Test"}


def show(root):
    st.markdown(theme.header("Import data", "Bring payments from another bank and make them ready for training"),
                unsafe_allow_html=True)
    st.info("Use synthetic or public data only. Real customer data does not belong in this project.",
            icon=":material/lock:")

    upload = st.file_uploader("CSV file with one payment per row", type=["csv", "txt"], key="import_file")
    if upload is not None:
        try:
            _import_form(upload, root)
        except imp.ImportProblem as exc:
            st.error(_md(exc))

    report = st.session_state.get("import_report")
    if report:
        _show_report(report, root)
    _show_earlier(root)


# ---------------------------------------------------------------- before the import
@st.cache_data(show_spinner="Reading the file…", max_entries=2)
def _sample(file_id, _upload):
    """The first rows. Cached by the upload's ID, because Streamlit reruns the page on every click."""
    return imp.read_sample(_upload)


def _import_form(upload, root):
    key = upload.file_id                                       # new widgets for every new file
    sample = _sample(key, upload)
    st.subheader("1. Check the file")
    st.dataframe(sample.head(5), hide_index=True, width="stretch")

    st.subheader("2. Match the columns")
    st.caption("Recognised names are filled in. Correct anything that is wrong. * = needed")
    mapping = _mapping_form(sample, key)
    try:
        imp.check_mapping(mapping, list(sample.columns))
    except imp.ImportProblem as exc:
        st.warning(_md(exc))
        return

    st.subheader("3. Check how the values are read")
    date_format = _date_form(sample, mapping, key)
    if date_format is None:
        return
    left, right = st.columns(2, gap="large")
    with left:
        currency, rates = _currency_form(sample, mapping, key)
    with right:
        formats = _format_form(sample, mapping, key)

    st.subheader("4. Clean and prepare")
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    name = c1.text_input("Name of the dataset", placeholder="e.g. my_bank", key=f"import_name_{key}")
    replace = c2.checkbox("Replace an earlier import with this name", key=f"import_replace_{key}")
    if st.button("Clean and prepare", type="primary", disabled=not name.strip(), key=f"import_run_{key}"):
        st.session_state.pop("import_report", None)
        with st.status("Working…") as status:
            try:
                options = imp.Options(mapping, date_format, currency, formats, rates)
                report = imp.prepare(upload, options, name, root, replace=replace,
                                     progress=lambda text: status.update(label=text))
            except imp.ImportProblem as exc:
                status.update(label="Not imported", state="error")
                st.error(_md(exc))
                return
            except OSError as exc:
                status.update(label="Not saved", state="error")
                st.error(f"The result could not be saved: {_md(exc)}. In Docker the data folder is read-only: "
                         "run the dashboard without Docker to import data.")
                return
            status.update(label="Done", state="complete")
        st.session_state["import_report"] = report


def _mapping_form(sample, key):
    columns, guessed, mapping = list(sample.columns), imp.guess_mapping(sample.columns), {}
    choices = [NOT_IN_FILE, *columns]
    sides = st.columns(3)
    for i, (name, spec) in enumerate(imp.FIELDS.items()):
        current = guessed.get(name, NOT_IN_FILE)
        chosen = sides[i % 3].selectbox(spec.label + (" *" if spec.required else ""), choices,
                                        index=choices.index(current), help=spec.help or None,
                                        key=f"import_map_{name}_{key}")
        if chosen != NOT_IN_FILE:
            mapping[name] = chosen
    return mapping


def _date_form(sample, mapping, key):
    text = imp.date_text(sample, mapping)
    formats = imp.detect_date_formats(text)
    if not formats:
        example = text.dropna().iloc[0] if text.notna().any() else "nothing"
        st.error(f"The dates could not be read. The first one is: {_md(example)}")
        return None
    example = text.dropna().iloc[0]
    meaning = lambda f: f"{example} means {pd.to_datetime(example, format=f, errors='coerce'):%d %B %Y, %H:%M}"
    if len(formats) == 1:
        st.markdown(f"**Dates:** {_md(meaning(formats[0]))}")
        return formats[0]
    chosen = st.radio("The dates can be read in more than one way. Which is right?", formats, index=None,
                      format_func=meaning, key=f"import_date_{key}")
    if chosen is None:
        st.warning("Choose how to read the dates.")
    return chosen


def _currency_form(sample, mapping, key):
    found = {imp.currency_name(v) for name in ("payment_currency", "receiving_currency") if name in mapping
             for v in sample[mapping[name]].dropna().unique()}
    currency = "US Dollar"
    if "payment_currency" not in mapping:
        names = list(imp.ROUGH_USD)
        currency = st.selectbox("All amounts are in", names, key=f"import_currency_{key}")
        found.add(currency)
    else:
        st.markdown(f"**Currencies:** {_md(', '.join(sorted(found)))}")
    rates = {}
    for unknown in sorted(found - set(imp.ROUGH_USD)):
        value = st.number_input(f"1 {unknown} in US dollars", min_value=0.0, value=None, format="%.6f",
                                key=f"import_rate_{unknown}_{key}")
        if value:
            rates[unknown] = value
    return currency, rates


def _format_form(sample, mapping, key):
    if "payment_format" not in mapping:
        st.caption(f"No payment type column: every payment gets the type {imp.OTHER}.")
        return {}
    values = sample[mapping["payment_format"]].dropna().str.strip().value_counts().index[:30]
    known = sorted(imp.VALID_PAYMENT_FORMATS)
    table = pd.DataFrame({"In the file": values, "Read as": [imp.guess_format(v) for v in values]})
    st.markdown("**Payment types** (change the right column if needed)")
    edited = st.data_editor(table, hide_index=True, disabled=["In the file"], width="stretch",
                            key=f"import_formats_{key}_{mapping['payment_format']}", column_config={
                                "Read as": st.column_config.SelectboxColumn(options=[*known, imp.OTHER],
                                                                            required=True)})
    return dict(zip(edited["In the file"], edited["Read as"]))


# ---------------------------------------------------------------- after the import
def _show_report(report, root):
    st.divider()
    st.subheader(f"Result: {report['name']}")
    if report["ready_for_training"]:
        st.success("The data is clean and ready for training.")
    for text in report["problems"]:
        st.error(_md(text))
    share = report["accepted"] / report["rows"]
    label = "–" if report["laundering"] is None else f"{report['laundering']:,}"
    st.markdown(theme.kpi_cards([
        ("Rows read", f"{report['rows']:,}", f"{report['from'][:10]} to {report['to'][:10]}"),
        ("Accepted", f"{report['accepted']:,}", f"{share:.1%} of the rows"),
        ("Rejected", f"{report['rejected']:,}", "kept in a separate file"),
        ("Accounts", f"{report['accounts']:,}", "senders and receivers"),
        ("Laundering", label, "labelled payments"),
    ]), unsafe_allow_html=True)

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Split by date**")
        st.dataframe(pd.DataFrame([{
            "Part": PART_TEXT[r["part"]], "From": r["from"].replace("T", " ")[:16], "Until": r["to"].replace("T", " ")[:16],
            "Rows": r["rows"], "Laundering": r["laundering"]} for r in report["splits"]]),
            hide_index=True, width="stretch")
    with right:
        st.markdown("**Why rows were rejected**")
        if report["rejected_reasons"]:
            st.dataframe(pd.DataFrame([{"Reason": REASON_TEXT.get(k, k), "Rows": v}
                                       for k, v in report["rejected_reasons"].items()]),
                         hide_index=True, width="stretch")
            rejected = imp.folders(report["name"], root)["quarantine"] / "rejected.csv"
            if rejected.exists() and rejected.stat().st_size < 50_000_000:
                st.download_button("Download the rejected rows", rejected.read_bytes(),
                                   file_name=f"{report['name']}_rejected.csv", mime="text/csv")
        else:
            st.caption("No row was rejected.")
    for text in report["warnings"]:
        st.warning(_md(text))
    if report["ready_for_training"]:
        st.markdown("**Next step:** train on this data from the project folder")
        st.code(f"python -m src.models.supervised.train_baselines --dataset {report['name']}", language="bat")


def _show_earlier(root):
    reports = imp.imported_datasets(root)
    if not reports:
        return
    st.divider()
    st.subheader("Imported datasets")
    st.dataframe(pd.DataFrame([{
        "Name": r["name"], "Imported": r["created"].replace("T", " "), "Accepted": r["accepted"],
        "Rejected": r["rejected"], "Laundering": r["laundering"],
        "Ready for training": r["ready_for_training"]} for r in reports]), hide_index=True, width="stretch")


def _md(text):
    """Text from the file, shown as it is: no Markdown and no formulas."""
    return "".join("\\" + c if c in r"\`*_{}[]<>()#+!|$~:" else c for c in str(text))