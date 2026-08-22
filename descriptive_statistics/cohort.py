"""Descriptive statistics for the ALS analysis cohort.

Shared by ``cohort_table1_temporal.ipynb`` and ``endpoint_statistics.ipynb``.

Everything here works on the RAW CSV scale: the ALSFRS-R items ``P1``..``P12``
take the values -1 (missing), 0, 1, 2, 3, 4. The training code
(``timehealthgan/data.py``) encodes them as category codes 0..5 (missing -> 0,
score s -> s + 1); the endpoint rules below are the raw-scale equivalents of
``BrainteaserDataModule.df_to_endpoint_tensor_dataset``, and
``test_cohort.py::test_snapshots_match_datamodule`` proves the two agree
snapshot for snapshot on the real cohort.

Cross-references are by symbol name rather than line number on purpose: ``data.py``
carries uncommitted working-tree edits and the paper sources live in another
repository, so line numbers do not stay true.

Requires ``statsmodels`` (>= 0.14; the pinned environment has 0.14.4) for the
Kaplan-Meier estimator in :func:`km_cumulative_incidence`. It is not listed in
``setup.py``, so an environment built from ``setup.py`` alone will not have it.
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

    The value-set assertion runs on the **train** split and on all 12 items, because
    ``encode_features`` fits the item categories on train and reuses them for test:
    if a value were absent from train the code mapping would differ from the one
    assumed here, and the exclusion needs ``-1`` to be present for every item.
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

    These are the epidemiological choices behind every survival number in the paper,
    so they live here rather than in a notebook cell:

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
    this block is at ``N=1520``.

    ``n_patients`` and ``n_visits`` land in the manuscript, so they are cross-checked against
    the statistics rather than trusted: a mismatch means the caller summarised one cohort and
    labelled it with another's totals.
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

    The output is the table the paper carries, caption included, so a notebook cell is
    paste-ready. Layout decisions, all forced by the manuscript (settled 2026-08-22):

    * The preprint text column is 390pt wide and this body is about 440pt at
      ``\\footnotesize`` whatever the labels say (the ``n (xx.x%)`` cells set the width), so
      the tabular is set in ``\\scriptsize`` with ``\\tabcolsep`` at 3pt, which measures
      378pt. The size is scoped to the tabular so the caption keeps the class size.
    * With the width solved that way the labels can be plain words: the status rows are
      indented under *Ever critical* instead of prevalent/incident, and the time rows reuse
      the same vocabulary.
    * ``[!t]``, not ``[t]``: at ``[t]`` LaTeX judges the float too tall for the top of a
      page and defers it, together with every later table, to the end of the document.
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

    Emitted as the paper carries it, caption included. The header is two-level (Train / Test
    over Snapshots / Positive) and the long endpoint names use the same abbreviation as the
    endpoint table, because a single-level header with the names spelled out overflows the
    390pt text column by about 30pt at ``\\footnotesize``.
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
