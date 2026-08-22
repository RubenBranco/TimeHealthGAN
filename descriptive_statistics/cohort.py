"""Descriptive statistics for the ALS analysis cohort.

Shared by ``cohort_table1_temporal.ipynb`` and ``endpoint_statistics.ipynb``.

Everything here works on the RAW CSV scale: the ALSFRS-R items ``P1``..``P12``
take the values -1 (missing), 0, 1, 2, 3, 4. The training code
(``timehealthgan/data.py``) encodes them as category codes 0..5 (missing -> 0,
score s -> s + 1); the endpoint rules below are the raw-scale equivalents of
``BrainteaserDataModule.df_to_endpoint_tensor_dataset``, and
``test_cohort.py::test_snapshots_match_datamodule`` proves the two agree
snapshot for snapshot on the real cohort.

Requires ``statsmodels`` for the Kaplan-Meier estimator in
:func:`km_cumulative_incidence` (pinned at 0.14.4 in ``setup.py``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

DATA_DIR = (
    Path.home() / "Research" / "Virtual-ALS-Patients" / "data" / "no_labels_no_birth_year"
)
ITEMS: List[str] = [f"P{j}" for j in range(1, 13)]
MISSING = -1
HORIZON_DAYS = 180

EXPECTED_PATIENTS = {"train": 1370, "test": 150}
EXPECTED_TRAIN_VISITS = 7265

# endpoint -> (short name, long name, raw-scale critical rule).  See section 4.2 of
# the paper's ``data.tex`` for the clinical definitions these mirror.
ENDPOINTS: Dict[int, Tuple[str, str, Callable[[pd.DataFrame], pd.Series]]] = {
    1: ("C1", "NIV", lambda df: df["P12"].between(0, 3)),
    2: ("C2", "Communication device", lambda df: df["P1"].between(0, 1)),
    3: ("C3", "PEG", lambda df: df["P3"].between(0, 2)),
    4: ("C4", "Caregiver", lambda df: df["P5"].between(0, 1) | df["P6"].between(0, 1)),
    5: ("C5", "Wheelchair", lambda df: df["P8"].between(0, 1)),
}
ENDPOINT_ITEMS: Dict[int, List[str]] = {
    1: ["P12"],
    2: ["P1"],
    3: ["P3"],
    4: ["P5", "P6"],
    5: ["P8"],
}


# --------------------------------------------------------------------------- loading
def add_visit_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Parse ``medianDate``, sort visits within patient, add ``visit_idx`` and ``t_days``.

    ``t_days`` is the integer number of days since the patient's first visit. It
    equals the cumulative sum of the per-visit deltas that ``data.py`` computes,
    so comparisons with the code path are exact.
    """
    out = df.copy()
    out["medianDate"] = pd.to_datetime(out["medianDate"], format="%Y-%m-%d")
    out = out.sort_values(["split", "REF", "medianDate"], kind="stable").reset_index(drop=True)
    grp = out.groupby("REF", sort=False)
    out["visit_idx"] = grp.cumcount()
    out["t_days"] = (out["medianDate"] - grp["medianDate"].transform("min")).dt.days.astype(int)
    return out


def _read_split(data_dir: Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(data_dir / f"{split}.csv")
    df["split"] = split
    return df


def load_analysis_cohort(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Train + test visits of the analysis cohort, one row per visit.

    Applies the same exclusion as ``BrainteaserDataModule.encode_features``: a
    patient is dropped when all 12 ALSFRS-R items are missing at every visit.
    Asserts the cohort sizes the paper reports.

    The value-set assertion runs on the train split, because ``encode_features`` fits
    the item categories there and reuses them for test.
    """
    raw = pd.concat([_read_split(data_dir, "train"), _read_split(data_dir, "test")], ignore_index=True)
    train_refs = set(raw.loc[raw["split"] == "train", "REF"])
    test_refs = set(raw.loc[raw["split"] == "test", "REF"])
    assert not (train_refs & test_refs), "REF values overlap between train and test"

    keep = raw.groupby("REF")[ITEMS].apply(lambda g: not (g == MISSING).all().all())
    df = raw[raw["REF"].map(keep)].reset_index(drop=True)
    df = add_visit_columns(df)

    n_patients = df.groupby("split")["REF"].nunique().to_dict()
    assert n_patients == EXPECTED_PATIENTS, n_patients
    n_train_visits = int((df["split"] == "train").sum())
    assert n_train_visits == EXPECTED_TRAIN_VISITS, n_train_visits
    train = df[df["split"] == "train"]
    for item in ITEMS:
        values = set(train[item].unique())
        assert values == {MISSING, 0, 1, 2, 3, 4}, (item, values)
        # test rows can only carry categories the train split defined
        assert set(df[item].unique()) <= values, (item, set(df[item].unique()) - values)
    return df


# --------------------------------------------------------------------------- per patient
def per_patient(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patient: ``split``, ``n_visits``, ``followup_days``, ``baseline_total``.

    ``baseline_total`` is the ALSFRS-R total (0-48) at the first visit, NaN when any
    of the 12 items is missing there.
    """
    grp = df.groupby("REF")
    first = df[df["visit_idx"] == 0].set_index("REF")
    complete = (first[ITEMS] != MISSING).all(axis=1)
    out = pd.DataFrame(
        {
            "split": grp["split"].first(),
            "n_visits": grp.size(),
            "followup_days": grp["t_days"].max(),
            "baseline_total": first[ITEMS].sum(axis=1).where(complete),
        }
    )
    return out


def intervisit_intervals(df: pd.DataFrame) -> pd.Series:
    """Days between consecutive visits, one value per consecutive pair, pooled over patients."""
    d = df.groupby("REF")["t_days"].diff()
    return d.dropna().astype(int).rename("interval_days")


# --------------------------------------------------------------------------- endpoints
def endpoint_patients(df: pd.DataFrame, endpoint: int) -> pd.DataFrame:
    """Per-patient endpoint status for one endpoint.

    Columns: ``split``, ``observed`` (a defining item is non-missing at some visit),
    ``followup_days``, ``event_idx`` / ``event_days`` (first critical visit, NaN if
    never), ``status``:

    * ``excluded``  - no defining item observed at any visit (data.py skips the patient)
    * ``prevalent`` - critical at the first visit (contributes no snapshots)
    * ``incident``  - first critical visit at index > 0
    * ``never``     - never critical (censored at the last visit)
    """
    _, _, rule = ENDPOINTS[endpoint]
    items = ENDPOINT_ITEMS[endpoint]
    critical = rule(df)
    observed = (df[items] != MISSING).any(axis=1)
    grp = df.assign(_observed=observed).groupby("REF")
    out = pd.DataFrame(
        {
            "split": grp["split"].first(),
            "observed": grp["_observed"].any(),
            "followup_days": grp["t_days"].max(),
        }
    )
    first_critical = df.loc[critical].groupby("REF")[["visit_idx", "t_days"]].first()
    out["event_idx"] = first_critical["visit_idx"].reindex(out.index)
    out["event_days"] = first_critical["t_days"].reindex(out.index)
    out["status"] = np.select(
        [~out["observed"], out["event_idx"] == 0, out["event_idx"] > 0],
        ["excluded", "prevalent", "incident"],
        default="never",
    )
    return out


def endpoint_snapshots(df: pd.DataFrame, endpoint: int, k: int = HORIZON_DAYS) -> pd.DataFrame:
    """The snapshots the 180-day prognostic task uses, labelled exactly as
    ``BrainteaserDataModule.df_to_endpoint_tensor_dataset`` does.

    Eligible: patients with ``status != "excluded"``, visits strictly before the first
    critical visit (all visits when never critical). ``label`` is 1 when the patient
    reaches the endpoint within ``k`` days of the snapshot (``t_days + k >= event_days``,
    inclusive).
    """
    pat = endpoint_patients(df, endpoint)
    cols = ["REF", "split", "visit_idx", "t_days"]
    s = df[cols].merge(
        pat[["event_idx", "event_days", "status"]],
        left_on="REF",
        right_index=True,
        how="left",
    )
    s = s[s["status"] != "excluded"]
    s = s[s["event_idx"].isna() | (s["visit_idx"] < s["event_idx"])].copy()
    has_event = s["event_days"].notna()
    s["label"] = (has_event & (s["t_days"] + k >= s["event_days"])).astype(int)
    return s[cols + ["label"]].reset_index(drop=True)


# --------------------------------------------------------------------------- kaplan-meier
KM_LANDMARK_DAYS: Tuple[int, ...] = (180, 365, 730)
# row labels of the cumulative-incidence block in the paper's table
KM_LANDMARK_LABELS: Dict[int, str] = {180: "By 180 days", 365: "By 1 year", 730: "By 2 years"}


def km_inputs(patients: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Time-to-event inputs for one endpoint, from a :func:`endpoint_patients` frame.

    * **at risk** - patients whose ``status`` is ``incident`` or ``never``. Prevalent
      patients are already critical when follow-up starts and excluded patients never
      have the defining item observed, so neither can contribute time at risk.
    * **duration** - ``event_days`` for incident patients (first critical visit),
      ``followup_days`` for never-critical ones (censored at the last visit).
    * **event** - 1 for incident, 0 for never.

    Returns ``(durations, events)``, aligned and ready for
    :func:`km_cumulative_incidence`.
    """
    at_risk = patients[patients["status"].isin(["incident", "never"])]
    is_incident = (at_risk["status"] == "incident").to_numpy()
    durations = np.where(
        is_incident, at_risk["event_days"].to_numpy(), at_risk["followup_days"].to_numpy()
    ).astype(float)
    return durations, is_incident.astype(int)


def km_landmarks(durations, events, days=KM_LANDMARK_DAYS) -> Dict[int, float]:
    """Kaplan-Meier cumulative incidence at each landmark time.

    The estimator is a step function that is right-continuous (``where="post"``), so
    the value at a landmark is the estimate carried by the last row at or before it.
    """
    km = km_cumulative_incidence(durations, events)
    return {int(d): float(km.loc[km["time"] <= d, "cum_incidence"].iloc[-1]) for d in days}


def km_cumulative_incidence(durations, events) -> pd.DataFrame:
    """Kaplan-Meier cumulative incidence ``1 - S(t)``, estimated by statsmodels' ``SurvfuncRight``.

    ``durations``: time to event or censoring; ``events``: 1 = event, 0 = censored.
    One row per distinct event time, carrying the estimator's number at risk, number
    of events, and survival probability (subjects censored at ``t`` are still at risk
    at ``t``). Two rows are added for plotting only: a time-0 row (no events) unless an
    event occurs at 0, and a final row repeating the last estimate at the last observed
    time so a ``where="post"`` step plot spans the follow-up.
    """
    from statsmodels.duration.survfunc import SurvfuncRight

    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    assert t.shape == e.shape and t.ndim == 1
    assert (t >= 0).all()
    sf = SurvfuncRight(t, e)
    rows = []
    if sf.surv_times.size == 0 or sf.surv_times[0] > 0:
        rows.append((0.0, int(t.size), 0, 1.0, 0.0))
    for tt, prob, at_risk, d in zip(sf.surv_times, sf.surv_prob, sf.n_risk, sf.n_events):
        rows.append((float(tt), int(at_risk), int(d), float(prob), 1.0 - float(prob)))
    t_last = float(t.max()) if t.size else 0.0
    if t_last > rows[-1][0]:
        rows.append((t_last, int((t >= t_last).sum()), 0, rows[-1][3], rows[-1][4]))
    return pd.DataFrame(rows, columns=["time", "at_risk", "n_events", "survival", "cum_incidence"])


# --------------------------------------------------------------------------- formatting
def fmt_int(n, thousands: bool = True) -> str:
    n = int(round(float(n)))
    return f"{n:,}" if thousands else str(n)


def fmt_pct(num, den, decimals: int = 1, thousands: bool = True) -> str:
    """``n (xx.x\\%)``; ``n (--)`` when the denominator is zero (no population to be a share of)."""
    den = float(den)
    if den == 0:
        return f"{fmt_int(num, thousands)} (--)"
    return f"{fmt_int(num, thousands)} ({100.0 * float(num) / den:.{decimals}f}\\%)"


def fmt_share(fraction, decimals: int = 1) -> str:
    """A bare percentage, for statistics that are a proportion rather than a count."""
    if pd.isna(fraction):
        return "--"
    return f"{100.0 * float(fraction):.{decimals}f}\\%"


def _quantiles(series) -> Tuple[float, float, float, float, float]:
    s = pd.Series(series).dropna().astype(float)
    if s.empty:
        return (np.nan,) * 5
    return s.min(), s.quantile(0.25), s.median(), s.quantile(0.75), s.max()


def _num(x, decimals: int) -> str:
    return f"{float(x):.{decimals}f}"


def fmt_dist(series, decimals: int = 0) -> str:
    """Same layout as the numerical rows of the existing Table 1.

    ``--`` when there is nothing to summarise, so an empty or all-missing series can
    never paste a literal ``nan`` into the manuscript.
    """
    mn, q1, med, q3, mx = _quantiles(series)
    if pd.isna(med):
        return "--"
    return (
        f"Min: {_num(mn, decimals)}, Q1: {_num(q1, decimals)}, Median: {_num(med, decimals)}, "
        f"Q3: {_num(q3, decimals)}, Max: {_num(mx, decimals)}"
    )


def fmt_miqr(median, q1, q3, decimals: int = 0) -> str:
    """``median [q1--q3]``; ``--`` when there is nothing to summarise (NaN median)."""
    if pd.isna(median):
        return "--"
    return f"{_num(median, decimals)} [{_num(q1, decimals)}--{_num(q3, decimals)}]"


def fmt_median_iqr(series, decimals: int = 0) -> str:
    _, q1, med, q3, _ = _quantiles(series)
    return fmt_miqr(med, q1, q3, decimals)


# --------------------------------------------------------------------------- table 1, longitudinal rows
def temporal_stats(df: pd.DataFrame) -> List[dict]:
    """Ordered longitudinal statistics for one cohort (``df`` already restricted to it)."""
    pp = per_patient(df)
    n = len(pp)
    multi = pp[pp["n_visits"] >= 2]
    intervals = intervisit_intervals(df)
    baseline = pp["baseline_total"].dropna()
    return [
        dict(label="Visits per patient", kind="dist", values=pp["n_visits"], note=None),
        dict(
            label="Single-visit patients",
            kind="count",
            count=int((pp["n_visits"] == 1).sum()),
            den=n,
            note=f"of N = {n} patients",
        ),
        dict(
            label="Follow-up duration (days)",
            kind="dist",
            values=multi["followup_days"],
            note=f"n = {len(multi)} patients with $\\geq$ 2 visits",
        ),
        dict(
            label="Inter-visit interval (days)",
            kind="dist",
            values=intervals,
            note=f"n = {len(intervals)} consecutive visit pairs",
        ),
        dict(
            label="Baseline ALSFRS-R total",
            kind="dist",
            values=baseline,
            note=f"n = {len(baseline)} patients with all 12 items observed at first visit",
        ),
    ]


def temporal_stats_frame(stats: List[dict], cohort: str) -> pd.DataFrame:
    rows = []
    for s in stats:
        if s["kind"] == "dist":
            mn, q1, med, q3, mx = _quantiles(s["values"])
            rows.append(
                dict(cohort=cohort, statistic=s["label"], n=int(pd.Series(s["values"]).dropna().size),
                     min=mn, q1=q1, median=med, q3=q3, max=mx, count=np.nan, pct=np.nan)
            )
        else:
            rows.append(
                dict(cohort=cohort, statistic=s["label"], n=s["den"], min=np.nan, q1=np.nan, median=np.nan,
                     q3=np.nan, max=np.nan, count=s["count"], pct=100.0 * s["count"] / s["den"])
            )
    return pd.DataFrame(rows, columns=["cohort", "statistic", "n", "min", "q1", "median", "q3", "max", "count", "pct"])


def latex_table1_block(stats: List[dict], n_patients: int, n_visits: int) -> str:
    """Row block for the existing longtable in data.tex (columns: blank, label, statistics).

    Matches the surrounding rows: ``Min/Q1/Median/Q3/Max`` for distributions, ``n (xx.xx\\%)``
    without thousands separators for counts, ``\\makecell[l]`` for two-line cells. Every row
    carries its own denominator, because the host table's column header says ``N=1560`` while
    this block is at ``N=1520``. ``n_patients`` and ``n_visits`` are cross-checked against
    the statistics rather than trusted.
    """
    by_label = {s["label"]: s for s in stats}
    assert int(by_label["Single-visit patients"]["den"]) == int(n_patients), (
        by_label["Single-visit patients"]["den"], n_patients
    )
    visits_seen = int(pd.Series(by_label["Visits per patient"]["values"]).sum())
    assert visits_seen == int(n_visits), (visits_seen, n_visits)

    # no thousands separators: the host table's own header reads "(N=1560)"
    header = (
        f"Longitudinal Follow-up (N={fmt_int(n_patients, thousands=False)} patients, "
        f"{fmt_int(n_visits, thousands=False)} visits)"
    )
    lines = [f"\\multicolumn{{3}}{{l}}{{\\textbf{{{header}}}}} \\\\"]
    for s in stats:
        if s["kind"] == "dist":
            cell = fmt_dist(s["values"])
        else:
            cell = fmt_pct(s["count"], s["den"], decimals=2, thousands=False)
        if s.get("note"):
            cell = f"\\makecell[l]{{{cell}\\\\({s['note']})}}"
        lines.append(f" & {s['label']} & {cell} \\\\")
    return "\n".join(lines)


# --------------------------------------------------------------------------- endpoint tables
def endpoint_summary(df: pd.DataFrame, k: int = HORIZON_DAYS):
    """Long-form statistics for every endpoint, plus the per-endpoint patient and snapshot frames.

    Returns ``(summary, patients, snapshots)``. ``summary`` has columns
    ``endpoint, split, statistic, value``; ``patients[e]`` / ``snapshots[e]`` are the
    frames from :func:`endpoint_patients` / :func:`endpoint_snapshots`.
    """
    patients: Dict[int, pd.DataFrame] = {}
    snapshots: Dict[int, pd.DataFrame] = {}
    rows = []
    n_total = int(df["REF"].nunique())
    for e, (short, _, _) in ENDPOINTS.items():
        pat = endpoint_patients(df, e)
        snap = endpoint_snapshots(df, e, k)
        patients[e], snapshots[e] = pat, snap

        def add(split, statistic, value):
            rows.append(dict(endpoint=short, split=split, statistic=statistic, value=float(value)))

        counts = pat["status"].value_counts()
        add("all", "patients_total", n_total)
        for split in ("train", "test"):   # the caption names the split sizes
            add(split, "patients", int(df.loc[df["split"] == split, "REF"].nunique()))
        add("all", "patients_observed", int((pat["status"] != "excluded").sum()))
        for status in ("prevalent", "incident", "never", "excluded"):
            add("all", status, int(counts.get(status, 0)))
        # prevalent + incident: the patients ever reaching the critical state
        add("all", "ever_critical", int(counts.get("prevalent", 0) + counts.get("incident", 0)))

        durations, events = km_inputs(pat)
        add("all", "at_risk", int(durations.size))
        # patients censored at day 0 (single-visit) are at risk but contribute no follow-up
        add("all", "at_risk_effective", int((durations > 0).sum()))
        landmarks = km_landmarks(durations, events)
        for day in KM_LANDMARK_DAYS:
            add("all", f"km_cuminc_{day}", landmarks[day])

        incident_days = pat.loc[pat["status"] == "incident", "event_days"]
        never_days = pat.loc[pat["status"] == "never", "followup_days"]
        for name, series in (("days_to_transition", incident_days), ("never_followup_days", never_days)):
            _, q1, med, q3, _ = _quantiles(series) if len(series) else (np.nan,) * 5
            add("all", f"{name}_q1", q1)
            add("all", f"{name}_median", med)
            add("all", f"{name}_q3", q3)
        for split, s in (("all", snap), ("train", snap[snap["split"] == "train"]), ("test", snap[snap["split"] == "test"])):
            add(split, "snapshots", len(s))
            add(split, "positive", int(s["label"].sum()))
            add(split, "negative", int((s["label"] == 0).sum()))
    summary = pd.DataFrame(rows, columns=["endpoint", "split", "statistic", "value"])
    return summary, patients, snapshots


def summary_value(summary: pd.DataFrame, endpoint: int, statistic: str, split: str = "all") -> float:
    short = ENDPOINTS[endpoint][0]
    m = summary[(summary["endpoint"] == short) & (summary["split"] == split) & (summary["statistic"] == statistic)]
    assert len(m) == 1, (endpoint, split, statistic, len(m))
    return float(m["value"].iloc[0])


# long endpoint names as the paper's tables print them (column headers and row labels alike)
LONG_NAME_ABBREV: Dict[str, str] = {"Communication device": "Comm.\\ device"}


def _short_long_header() -> Tuple[str, str]:
    shorts = " & ".join(ENDPOINTS[e][0] for e in ENDPOINTS)
    longs = " & ".join(LONG_NAME_ABBREV.get(ENDPOINTS[e][1], ENDPOINTS[e][1]) for e in ENDPOINTS)
    return f" & {shorts} \\\\", f" & {longs} \\\\"


def latex_endpoint_table(summary: pd.DataFrame, k: int = HORIZON_DAYS) -> str:
    """Endpoint statistics table (endpoints as columns), for the endpoint section of data.tex.

    Caption included, so a notebook cell is paste-ready. The tabular is scoped to
    ``\\scriptsize`` at 3pt column padding, which is what fits the 390pt text column, and
    the float is ``[!t]``, because at ``[t]`` LaTeX defers it to the end of the document.
    """
    es = list(ENDPOINTS)
    v = lambda e, stat, split="all": summary_value(summary, e, stat, split)

    def row(label, cells):
        return f"{label} & " + " & ".join(cells) + " \\\\"

    def span(text):
        return f"\\multicolumn{{6}}{{@{{}}l}}{{\\textbf{{{text}}}}} \\\\"

    n_total = int(v(1, "patients_total"))
    n_train, n_test = int(v(1, "patients", "train")), int(v(1, "patients", "test"))
    head_short, head_long = _short_long_header()
    caption = (
        f"Clinical endpoint statistics over the {fmt_int(n_total)} patients of the analysis cohort "
        f"({fmt_int(n_train)} train, {fmt_int(n_test)} test). A patient counts towards an endpoint "
        "only when its defining ALSFRS-R item is observed at some visit, and the status rows are "
        "percentages of those patients: critical at the first visit, critical for the first time "
        "during follow-up, or never critical within the observed visits. Days from first visit run "
        "to the first critical visit for patients who become critical during follow-up, and to the "
        "last visit for patients who never do, where single-visit patients contribute 0 days. "
        "Cumulative incidence is the Kaplan--Meier estimate among patients not critical at the "
        "first visit, with never-critical patients censored at their last visit. Eligible snapshots "
        "are the visits before the first critical visit, and a snapshot is positive when the "
        f"patient reaches the critical state within {k} days."
    )
    lines = [
        "\\begin{table}[!t]",
        "\\centering",
        "{\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{@{}lrrrrr@{}}",
        "\\toprule",
        head_short,
        head_long,
        "\\midrule",
        span(f"Patients (N = {fmt_int(n_total)})"),
        row("Defining item observed", [fmt_pct(v(e, "patients_observed"), n_total) for e in es]),
        row("Ever critical", [fmt_pct(v(e, "ever_critical"), v(e, "patients_observed")) for e in es]),
        row("\\quad at first visit", [fmt_pct(v(e, "prevalent"), v(e, "patients_observed")) for e in es]),
        row("\\quad during follow-up", [fmt_pct(v(e, "incident"), v(e, "patients_observed")) for e in es]),
        row("Never critical", [fmt_pct(v(e, "never"), v(e, "patients_observed")) for e in es]),
        "\\midrule",
        span("Days from first visit to the critical state or to the last visit, median [IQR]"),
        row("Critical during follow-up",
            [fmt_miqr(v(e, "days_to_transition_median"), v(e, "days_to_transition_q1"), v(e, "days_to_transition_q3")) for e in es]),
        row("Never critical",
            [fmt_miqr(v(e, "never_followup_days_median"), v(e, "never_followup_days_q1"), v(e, "never_followup_days_q3")) for e in es]),
        "\\midrule",
        span("Cumulative incidence (Kaplan--Meier)"),
    ] + [
        row(KM_LANDMARK_LABELS.get(day, f"By {day} days"), [fmt_share(v(e, f"km_cuminc_{day}")) for e in es])
        for day in KM_LANDMARK_DAYS
    ] + [
        "\\midrule",
        span(f"Snapshots ({k}-day horizon)"),
        row("Eligible", [fmt_int(v(e, "snapshots")) for e in es]),
        row("Positive", [fmt_pct(v(e, "positive"), v(e, "snapshots")) for e in es]),
        row("Negative", [fmt_pct(v(e, "negative"), v(e, "snapshots")) for e in es]),
        "\\bottomrule",
        "\\end{tabular}}",
        f"\\caption{{{caption}}}",
        "\\label{table:data.endpoint.statistics}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def latex_endpoint_split_table(summary: pd.DataFrame, k: int = HORIZON_DAYS) -> str:
    """Snapshot counts and positive rate per split: the balance the prognostic AUROCs see.

    Caption included. The header is two-level (Train / Test over Snapshots / Positive),
    which is what keeps the endpoint names inside the 390pt text column.
    """
    v = lambda e, stat, split: summary_value(summary, e, stat, split)
    n_train, n_test = int(v(1, "patients", "train")), int(v(1, "patients", "test"))
    caption = (
        f"Snapshots of the {k}-day prognostic task per endpoint and split, with positives as a "
        "percentage of the snapshots in that split. The split follows the patient split defined at "
        f"the end of this subsection ({fmt_int(n_train)} training and {fmt_int(n_test)} test patients). "
        "The real-data baseline is trained on the training snapshots, and every classifier is "
        "evaluated on the test snapshots."
    )
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Train} & \\multicolumn{2}{c}{Test} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
        "Endpoint & Snapshots & Positive & Snapshots & Positive \\\\",
        "\\midrule",
    ]
    for e, (short, long_, _) in ENDPOINTS.items():
        cells = [
            fmt_int(v(e, "snapshots", "train")),
            fmt_pct(v(e, "positive", "train"), v(e, "snapshots", "train")),
            fmt_int(v(e, "snapshots", "test")),
            fmt_pct(v(e, "positive", "test"), v(e, "snapshots", "test")),
        ]
        lines.append(f"{short} ({LONG_NAME_ABBREV.get(long_, long_)}) & " + " & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{{caption}}}",
        "\\label{table:data.endpoint.split}",
        "\\end{table}",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- synthetic cohorts
DELTA_COLUMN = "medianDate"
# left edges of the visit-count strata the length-matched comparison standardises over;
# wide enough at the tail that a generated cohort is unlikely to leave one empty
VISIT_COUNT_BINS: Tuple[int, ...] = (1, 2, 3, 4, 5, 7, 10, 15)


def synthetic_cohort(gen_df: pd.DataFrame, split: str = "synthetic") -> pd.DataFrame:
    """One generated dataframe in the shape the endpoint functions expect.

    ``BrainteaserDataModule.sample_to_df`` decodes the items back to the raw scale
    (-1 missing, 0..4) and inverse-transforms ``medianDate`` into the per-visit day delta,
    so a generated frame differs from the CSV only in carrying deltas rather than dates.
    ``t_days`` is the running sum of those deltas with the first visit's delta dropped: the
    encoder writes 0 there and generators do not, and ``evaluation_notebooks/metrics.py``
    zeroes the same element before scoring.

    Visit order is the order the generator emitted the visits in; there is no date to sort
    on, so the row order is preserved rather than re-derived.
    """
    missing_cols = [c for c in ["REF", DELTA_COLUMN, *ITEMS] if c not in gen_df.columns]
    assert not missing_cols, missing_cols
    out = gen_df[["REF", DELTA_COLUMN, *ITEMS]].copy().reset_index(drop=True)
    # the categorical decode is the only thing standing between the model's category
    # codes and the raw-scale rules in ENDPOINTS; a code that reached here undecoded
    # would land on the wrong side of every threshold, silently
    values = set(np.unique(out[ITEMS].to_numpy()).tolist())
    assert values <= {float(v) for v in (MISSING, 0, 1, 2, 3, 4)}, sorted(values)
    deltas = out.pop(DELTA_COLUMN).astype(float)
    assert (deltas >= 0).all(), float(deltas.min())
    out["split"] = split
    out["visit_idx"] = out.groupby("REF", sort=False).cumcount()
    out["t_days"] = (
        deltas.where(out["visit_idx"] > 0, 0.0).groupby(out["REF"], sort=False).cumsum()
    )
    return out[["REF", "split", "visit_idx", "t_days", *ITEMS]]


def _pct(num, den) -> float:
    return 100.0 * float(num) / float(den) if den else np.nan


def prevalence_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Ever critical, critical at the first visit, and time to transition, per endpoint.

    Read off :func:`endpoint_patients` for whatever cohort ``df`` describes, real or
    generated, so both columns of the comparison are labelled by one function.

    Percentages are shares of the patients whose defining item is observed at some visit
    (``status != "excluded"``); ``days_to_critical_*`` summarise the incident patients only.
    """
    rows = []
    for e, (short, long_, _) in ENDPOINTS.items():
        pat = endpoint_patients(df, e)
        counts = pat["status"].value_counts()
        n_observed = int((pat["status"] != "excluded").sum())
        n_prevalent = int(counts.get("prevalent", 0))
        n_incident = int(counts.get("incident", 0))
        _, q1, median, q3, _ = _quantiles(pat.loc[pat["status"] == "incident", "event_days"])
        rows.append(
            dict(
                endpoint=short,
                name=long_,
                n_patients=int(len(pat)),
                n_observed=n_observed,
                n_prevalent=n_prevalent,
                n_incident=n_incident,
                n_never=int(counts.get("never", 0)),
                n_excluded=int(counts.get("excluded", 0)),
                observed_pct=_pct(n_observed, len(pat)),
                ever_pct=_pct(n_prevalent + n_incident, n_observed),
                first_visit_pct=_pct(n_prevalent, n_observed),
                incident_pct=_pct(n_incident, n_observed),
                days_to_critical_q1=q1,
                days_to_critical_median=median,
                days_to_critical_q3=q3,
            )
        )
    return pd.DataFrame(rows).set_index("endpoint")


def visit_stats(df: pd.DataFrame) -> pd.Series:
    """How much follow-up a cohort carries: visits per patient and days of follow-up."""
    pp = per_patient(df)
    _, visits_q1, visits_median, visits_q3, visits_max = _quantiles(pp["n_visits"])
    _, days_q1, days_median, days_q3, _ = _quantiles(pp["followup_days"])
    return pd.Series(
        {
            "n_patients": float(len(pp)),
            "n_visits": float(pp["n_visits"].sum()),
            "visits_mean": float(pp["n_visits"].mean()),
            "visits_q1": visits_q1,
            "visits_median": visits_median,
            "visits_q3": visits_q3,
            "visits_max": visits_max,
            "single_visit_pct": _pct(int((pp["n_visits"] == 1).sum()), len(pp)),
            "followup_days_mean": float(pp["followup_days"].mean()),
            "followup_days_q1": days_q1,
            "followup_days_median": days_median,
            "followup_days_q3": days_q3,
        }
    )


def visit_count_strata(n_visits, bins: Tuple[int, ...] = VISIT_COUNT_BINS) -> pd.Series:
    """Bin visit counts into the labelled, left-closed strata in ``bins``."""
    edges = [float(b) for b in bins] + [np.inf]
    labels = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if np.isinf(hi):
            labels.append(f"{int(lo)}+")
        elif hi - lo == 1:
            labels.append(str(int(lo)))
        else:
            labels.append(f"{int(lo)}-{int(hi) - 1}")
    return pd.cut(pd.Series(n_visits), bins=edges, right=False, labels=labels)


def ever_critical_by_visit_count(
    df: pd.DataFrame, endpoint: int, bins: Tuple[int, ...] = VISIT_COUNT_BINS
) -> pd.DataFrame:
    """Observed patients and their ever-critical share, within each visit-count stratum."""
    pat = endpoint_patients(df, endpoint)
    pat = pat.assign(n_visits=df.groupby("REF").size().reindex(pat.index))
    observed = pat[pat["status"] != "excluded"]
    strata = visit_count_strata(observed["n_visits"], bins)
    ever = observed["status"].isin(["prevalent", "incident"]).groupby(strata, observed=False)
    return pd.DataFrame({"n_observed": ever.size(), "ever_pct": 100.0 * ever.mean()})


def visit_count_weights(
    df: pd.DataFrame, endpoint: int, bins: Tuple[int, ...] = VISIT_COUNT_BINS
) -> pd.Series:
    """The visit-count distribution of one endpoint's observed patients, as weights."""
    n_observed = ever_critical_by_visit_count(df, endpoint, bins)["n_observed"]
    return n_observed / float(n_observed.sum())


def standardized_ever_pct(
    df: pd.DataFrame,
    endpoint: int,
    weights: pd.Series,
    bins: Tuple[int, ...] = VISIT_COUNT_BINS,
) -> Tuple[float, float]:
    """Ever-critical share of ``df``, reweighted to a reference visit-count distribution.

    Direct standardisation: ``df``'s stratum-specific shares combined with the reference
    cohort's stratum weights (:func:`visit_count_weights`), i.e. the ever-critical rate the
    cohort would show if its trajectories were as long as the reference's.

    A stratum ``df`` has no patients in is dropped and the surviving weights renormalised.
    The second return value is the share of the reference weight that survived, and should
    be quoted with the first.
    """
    table = ever_critical_by_visit_count(df, endpoint, bins)
    w = pd.Series(weights).reindex(table.index).fillna(0.0)
    present = table["ever_pct"].notna()
    covered = float(w[present].sum())
    if covered == 0:
        return np.nan, 0.0
    return float((w[present] * table.loc[present, "ever_pct"]).sum() / covered), covered


def aggregate_across_datasets(frames: List[pd.DataFrame], ddof: int = 0) -> pd.DataFrame:
    """Mean and standard deviation of a per-dataset frame, taken over the datasets.

    ``frames`` are one :func:`prevalence_stats` frame per generated dataset, sharing an
    index. Every quantity is computed per dataset first and only then averaged, never
    pooled into one cohort. ``ddof=0`` matches the other evaluation code.

    Returns a frame indexed like the inputs, with ``(statistic, "mean")`` and
    ``(statistic, "std")`` columns.
    """
    assert frames, "no datasets to aggregate"
    index = frames[0].index
    for f in frames:
        assert f.index.equals(index), "the frames describe different endpoints"
    stacked = pd.concat(frames, keys=range(len(frames)), names=["dataset"])
    numeric = stacked.select_dtypes("number").groupby(level=-1, sort=False)
    mean, std = numeric.mean(), numeric.std(ddof=ddof)
    out = pd.concat({"mean": mean, "std": std}, axis=1).swaplevel(axis=1)
    return out.loc[index, [(c, s) for c in mean.columns for s in ("mean", "std")]]


def fmt_mean_std(mean, std, decimals: int = 1, pm: str = "\u00b1") -> str:
    """``mean +/- std``; ``--`` when there is nothing to summarise.

    ``pm`` is the separator: the default reads in a notebook, ``"$\\pm$"`` in LaTeX.
    """
    if pd.isna(mean):
        return "--"
    return f"{float(mean):.{decimals}f} {pm} {float(std):.{decimals}f}"


# --------------------------------------------------------------------------- comparison tables
# the three blocks of the synthetic-vs-real table, and the statistic each reads
COMPARISON_BLOCKS: Tuple[Tuple[str, str], ...] = (
    ("Ever critical (%)", "ever_pct"),
    ("Critical at first visit (%)", "first_visit_pct"),
    ("Days to the critical state, median [IQR]", "days_to_critical"),
)


def endpoint_comparison(
    real_df: pd.DataFrame, runs: Dict[str, List[pd.DataFrame]], real_label: str = "Real (train)"
) -> pd.DataFrame:
    """Real against one or more generated cohorts, laid out as the paper's endpoint table.

    ``runs`` maps a label to that model's generated cohorts (:func:`synthetic_cohort`
    frames), in the order the columns should read; the same call therefore serves a
    two-source table and a three-source one. Endpoints are the columns, and the rows are
    the three blocks of :data:`COMPARISON_BLOCKS` with one row per source in each.

    Cells are finished strings: percentages as ``mean +/- sd`` over the datasets, times as
    ``median [q1--q3]`` of the per-dataset quantiles. Every number is computed per dataset
    before being averaged, by :func:`aggregate_across_datasets`.
    """
    real = prevalence_stats(real_df)
    aggregated = {
        label: aggregate_across_datasets([prevalence_stats(c) for c in cohorts])
        for label, cohorts in runs.items()
    }
    shorts = [short for short, _, _ in ENDPOINTS.values()]

    def percent_cells(statistic, label):
        if label is None:
            return [f"{real.loc[short, statistic]:.1f}" for short in shorts]
        agg = aggregated[label]
        return [
            fmt_mean_std(agg.loc[short, (statistic, "mean")], agg.loc[short, (statistic, "std")])
            for short in shorts
        ]

    def time_cells(label):
        quantiles = ("median", "q1", "q3")
        if label is None:
            return [fmt_miqr(*(real.loc[short, f"days_to_critical_{q}"] for q in quantiles))
                    for short in shorts]
        agg = aggregated[label]
        return [fmt_miqr(*(agg.loc[short, (f"days_to_critical_{q}", "mean")] for q in quantiles))
                for short in shorts]

    sources = [(real_label, None)] + [(label, label) for label in runs]
    index, rows = [], []
    for block, statistic in COMPARISON_BLOCKS:
        for name, label in sources:
            index.append((block, name))
            rows.append(time_cells(label) if statistic == "days_to_critical"
                        else percent_cells(statistic, label))
    columns = pd.MultiIndex.from_tuples(
        [(short, LONG_NAME_ABBREV.get(long_, long_)) for short, long_, _ in ENDPOINTS.values()]
    )
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index), columns=columns)


def controls(real_df: pd.DataFrame, runs: Dict[str, List[pd.DataFrame]]) -> pd.Series:
    """The checks the comparison table rests on, one value each rather than a table.

    Follow-up length, the range of the denominator over the five endpoints, and the
    ever-critical gap with and without standardising the length difference away.
    """
    real_visits, real_stats = visit_stats(real_df), prevalence_stats(real_df)
    weights = {e: visit_count_weights(real_df, e) for e in ENDPOINTS}
    shorts = [short for short, _, _ in ENDPOINTS.values()]

    def minmax(values) -> str:
        return f"{float(np.min(values)):.1f}--{float(np.max(values)):.1f}"

    entries = {
        "Real: mean visits per patient": f"{real_visits['visits_mean']:.2f}",
        "Real: single-visit patients (%)": f"{real_visits['single_visit_pct']:.1f}",
        "Real: defining item observed (%), min--max": minmax(real_stats["observed_pct"]),
    }
    for label, cohorts in runs.items():
        visits = pd.DataFrame([visit_stats(c) for c in cohorts])
        agg = aggregate_across_datasets([prevalence_stats(c) for c in cohorts])
        crude, matched = [], []
        for e, short in zip(ENDPOINTS, shorts):
            reference = real_stats.loc[short, "ever_pct"]
            crude.append(agg.loc[short, ("ever_pct", "mean")] - reference)
            matched.append(
                np.mean([standardized_ever_pct(c, e, weights[e])[0] for c in cohorts]) - reference
            )
        for field, decimals in (("visits_mean", 2), ("single_visit_pct", 1)):
            name = "mean visits per patient" if field == "visits_mean" else "single-visit patients (%)"
            entries[f"{label}: {name}"] = fmt_mean_std(
                visits[field].mean(), visits[field].std(ddof=0), decimals
            )
        entries[f"{label}: defining item observed (%), min--max"] = minmax(
            agg[("observed_pct", "mean")]
        )
        entries[f"{label}: ever-critical gap, crude (pp)"] = f"{np.mean(crude):+.1f}"
        entries[f"{label}: ever-critical gap, length-matched (pp)"] = f"{np.mean(matched):+.1f}"
    return pd.Series(entries)


def to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    """LaTeX source for a finished comparison frame, in the style of the paper's tables.

    Nothing here computes or rounds: ``df`` already carries formatted cells. A two-level
    column index prints as two header rows, a two-level row index as ``\\multicolumn`` block
    headers with the sources indented beneath. Only ``%`` and ``+/-`` are rewritten; every
    other character is passed through, so a frame may carry LaTeX directly.
    """
    n = df.shape[1]

    def cell(text) -> str:
        return str(text).replace("%", "\\%").replace("\u00b1", "$\\pm$")

    lines = [
        "\\begin{table}[!t]",
        "\\centering",
        "{\\footnotesize",
        "\\begin{tabular}{@{}l" + "r" * n + "@{}}",
        "\\toprule",
    ]
    header_levels = list(zip(*df.columns)) if df.columns.nlevels > 1 else [tuple(df.columns)]
    lines += [" & " + " & ".join(cell(c) for c in level) + " \\\\" for level in header_levels]
    lines.append("\\midrule")

    block_seen = None
    for index, row in df.iterrows():
        name = index
        if df.index.nlevels > 1:
            block, name = index[0], f"\\quad {index[-1]}"
            if block != block_seen:
                if block_seen is not None:
                    lines.append("\\midrule")
                lines.append(f"\\multicolumn{{{n + 1}}}{{@{{}}l}}{{\\textbf{{{cell(block)}}}}} \\\\")
                block_seen = block
        lines.append(f"{cell(name)} & " + " & ".join(cell(v) for v in row) + " \\\\")

    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\end{table}",
    ]
    return "\n".join(lines)
