"""Tests for descriptive_statistics/cohort.py.

Run:  cd descriptive_statistics && ~/miniconda3/envs/timehealthgan/bin/python -m pytest test_cohort.py -v
"""
import re

import numpy as np
import pandas as pd
import pytest

import cohort as C


# --------------------------------------------------------------------------- toy data
def make_patient(ref, days, split="train", **items):
    """One patient with visits at the given day offsets.

    Every ALSFRS-R item defaults to 4 (observed, normal). Override with a scalar
    (same value at every visit) or a list (one value per visit), e.g. P12=[4, 3].
    """
    base = pd.Timestamp("2020-01-01")
    rows = []
    for i, d in enumerate(days):
        row = {
            "REF": float(ref),
            "split": split,
            "medianDate": (base + pd.Timedelta(days=d)).strftime("%Y-%m-%d"),
        }
        for item in C.ITEMS:
            v = items.get(item, 4)
            row[item] = float(v[i] if isinstance(v, (list, tuple)) else v)
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def toy():
    df = pd.concat(
        [
            make_patient(1, [0, 100, 250, 400], P12=[4, 4, 3, 2]),          # C1 incident at idx 2 (day 250)
            make_patient(2, [0, 60], P12=[4, 4]),                            # C1 never, short follow-up
            make_patient(3, [0], P12=[1]),                                   # C1 prevalent
            make_patient(4, [0, 30], P12=[-1, -1]),                          # C1 excluded (item never observed)
            make_patient(5, [0, 180], P12=[4, 3]),                           # C1 event exactly 180 d after visit 0
            make_patient(6, [0, 90], split="test", P5=[2, 2], P6=[4, 1]),    # C4 incident via P6 at idx 1
            make_patient(7, [0, 50], split="test", P5=[-1, -1], P6=[-1, 3]), # C4 observed via P6 only, never
            make_patient(8, [0, 20], P5=[-1, -1], P6=[-1, -1]),              # C4 excluded; C1 never
        ],
        ignore_index=True,
    )
    return C.add_visit_columns(df)


# --------------------------------------------------------------------------- rules
def test_endpoint_rules_are_raw_scale():
    frame = pd.DataFrame({f"P{j}": [-1, 0, 1, 2, 3, 4] for j in range(1, 13)})
    expect = {
        1: [False, True, True, True, True, False],   # P12 <= 3
        2: [False, True, True, False, False, False], # P1 <= 1
        3: [False, True, True, True, False, False],  # P3 <= 2
        4: [False, True, True, False, False, False], # P5 <= 1 or P6 <= 1
        5: [False, True, True, False, False, False], # P8 <= 1
    }
    for e, (short, _, rule) in C.ENDPOINTS.items():
        assert short == f"C{e}"
        assert rule(frame).tolist() == expect[e], e


def test_endpoint_c4_is_an_or():
    frame = pd.DataFrame({f"P{j}": [4, 4, 4] for j in range(1, 13)})
    frame["P5"] = [1, 4, 4]
    frame["P6"] = [4, 1, 4]
    assert C.ENDPOINTS[4][2](frame).tolist() == [True, True, False]


# --------------------------------------------------------------------------- visit columns
def test_add_visit_columns():
    df = make_patient(9, [0, 10, 45])
    out = C.add_visit_columns(df)
    assert out["visit_idx"].tolist() == [0, 1, 2]
    assert out["t_days"].tolist() == [0, 10, 45]
    assert str(out["medianDate"].dtype).startswith("datetime64")


def test_add_visit_columns_sorts_unsorted_input():
    df = make_patient(9, [45, 0, 10]).iloc[[0, 1, 2]]
    out = C.add_visit_columns(df)
    assert out["t_days"].tolist() == [0, 10, 45]


# --------------------------------------------------------------------------- per patient
def test_per_patient(toy):
    pp = C.per_patient(toy)
    assert pp.loc[1.0, "n_visits"] == 4
    assert pp.loc[1.0, "followup_days"] == 400
    assert pp.loc[1.0, "baseline_total"] == 48
    assert pp.loc[3.0, "baseline_total"] == 45            # P12 = 1 at baseline
    assert np.isnan(pp.loc[4.0, "baseline_total"])       # P12 missing at baseline
    assert np.isnan(pp.loc[7.0, "baseline_total"])       # P5 and P6 missing at baseline
    assert pp.loc[6.0, "split"] == "test"
    assert len(pp) == 8


def test_intervisit_intervals(toy):
    iv = C.intervisit_intervals(toy)
    assert sorted(iv.tolist()) == [20, 30, 50, 60, 90, 100, 150, 150, 180]


# --------------------------------------------------------------------------- formatters
def test_formatters():
    assert C.fmt_int(1520) == "1,520"
    assert C.fmt_int(1520, thousands=False) == "1520"
    assert C.fmt_pct(336, 1370) == "336 (24.5\\%)"
    assert C.fmt_pct(336, 1370, decimals=2, thousands=False) == "336 (24.53\\%)"
    assert C.fmt_pct(1500, 1520) == "1,500 (98.7\\%)"
    assert C.fmt_dist(pd.Series([1, 2, 4, 7, 31])) == "Min: 1, Q1: 2, Median: 4, Q3: 7, Max: 31"
    # quartiles of this series are exactly 63 / 92 / 162 under pandas' default
    # (linear) quantiles, which is what the tables use throughout
    assert C.fmt_median_iqr(pd.Series([63, 63, 92, 162, 162])) == "92 [63--162]"
    assert C.fmt_miqr(91.5, 62.5, 161.5) == "92 [62--162]"   # Python round-half-even formatting
    assert C.fmt_miqr(float("nan"), float("nan"), float("nan")) == "--"


def test_quantiles_are_linear_not_nearest():
    """Every IQR in the paper depends on this: pandas' default (linear) interpolation.

    ``[1, 2, 3, 4]`` has no data point at Q1/median/Q3, so linear (1.75 / 2.5 / 3.25)
    and ``nearest`` (2 / 2 or 3 / 3) disagree on all three.
    """
    s = pd.Series([1, 2, 3, 4])
    assert C.fmt_dist(s, decimals=2) == "Min: 1.00, Q1: 1.75, Median: 2.50, Q3: 3.25, Max: 4.00"
    assert C.fmt_median_iqr(s, decimals=2) == "2.50 [1.75--3.25]"


def test_fmt_dist_on_nothing_to_summarise():
    """A cohort with no multi-visit patient must not paste ``Min: nan`` into the paper."""
    assert C.fmt_dist(pd.Series([], dtype=float)) == "--"
    assert C.fmt_dist(pd.Series([np.nan, np.nan])) == "--"
    assert C.fmt_median_iqr(pd.Series([], dtype=float)) == "--"


def test_fmt_pct_on_zero_denominator():
    assert C.fmt_pct(0, 0) == "0 (--)"
    assert C.fmt_pct(0, 0, decimals=2, thousands=False) == "0 (--)"
    assert C.fmt_pct(0, 5) == "0 (0.0\\%)"


# --------------------------------------------------------------------------- real data
needs_data = pytest.mark.skipif(not C.DATA_DIR.exists(), reason="cohort data not available")


@needs_data
def test_load_analysis_cohort_numbers():
    df = C.load_analysis_cohort()
    assert df.groupby("split")["REF"].nunique().to_dict() == {"train": 1370, "test": 150}
    assert (df["split"] == "train").sum() == 7265
    pp = C.per_patient(df[df["split"] == "train"])
    v = pp["n_visits"]
    assert (v.median(), v.quantile(0.25), v.quantile(0.75), v.min(), v.max()) == (4, 2, 7, 1, 31)
    assert (v == 1).sum() == 336
    assert df["t_days"].min() == 0
    gaps = df.groupby("REF")["t_days"].diff().dropna()
    # one genuine duplicate visit date in the cohort: test REF 920.0 has two
    # different ALSFRS-R records on 2005-12-31, which data.py also keeps
    assert int((gaps == 0).sum()) == 1


@needs_data
def test_raw_csv_rows_are_already_in_date_order():
    """``add_visit_columns`` sorts, so ``t_days`` is monotone by construction and
    asserting on it proves nothing. The claim worth pinning is about the input: the
    CSVs are already in per-patient date order, so the sort is a safety net rather
    than a correction, and ``visit_idx`` matches the CSV row order ``data.py`` uses.
    """
    raw = pd.concat(
        [C._read_split(C.DATA_DIR, "train"), C._read_split(C.DATA_DIR, "test")], ignore_index=True
    )
    raw["medianDate"] = pd.to_datetime(raw["medianDate"], format="%Y-%m-%d")
    out_of_order = raw.groupby("REF", sort=False)["medianDate"].apply(lambda s: (s.diff().dt.days < 0).any())
    assert not out_of_order.any(), sorted(out_of_order[out_of_order].index)


@needs_data
def test_train_split_carries_every_alsfrs_value_for_every_item():
    """``encode_features`` fits the categories on train and reuses them for test, and
    the all-missing exclusion needs -1 present in train for all 12 items.
    ``load_analysis_cohort`` asserts this; pin the fact it rests on.
    """
    train = C.load_analysis_cohort()
    train = train[train["split"] == "train"]
    for item in C.ITEMS:
        assert set(train[item].unique()) == {-1, 0, 1, 2, 3, 4}, item


# --------------------------------------------------------------------------- endpoints
def test_endpoint_patients_c1(toy):
    pat = C.endpoint_patients(toy, 1)
    assert pat["status"].to_dict() == {
        1.0: "incident", 2.0: "never", 3.0: "prevalent", 4.0: "excluded",
        5.0: "incident", 6.0: "never", 7.0: "never", 8.0: "never",
    }
    assert pat.loc[1.0, "event_idx"] == 2 and pat.loc[1.0, "event_days"] == 250
    assert pat.loc[5.0, "event_idx"] == 1 and pat.loc[5.0, "event_days"] == 180
    assert pat.loc[3.0, "event_idx"] == 0 and pat.loc[3.0, "event_days"] == 0
    assert np.isnan(pat.loc[2.0, "event_idx"])
    assert not pat.loc[4.0, "observed"]
    assert pat.loc[2.0, "followup_days"] == 60


def test_endpoint_patients_c4(toy):
    pat = C.endpoint_patients(toy, 4)
    assert pat.loc[6.0, "status"] == "incident" and pat.loc[6.0, "event_days"] == 90
    assert pat.loc[7.0, "status"] == "never" and pat.loc[7.0, "observed"]   # P6 observed at idx 1 only
    assert pat.loc[8.0, "status"] == "excluded"
    assert (pat.drop([6.0, 7.0, 8.0])["status"] == "never").all()


def test_endpoint_snapshots_c1(toy):
    s = C.endpoint_snapshots(toy, 1)
    assert s.columns.tolist() == ["REF", "split", "visit_idx", "t_days", "label"]
    # prevalent (3) and excluded (4) contribute nothing; visits at/after the event are dropped
    assert s.groupby("REF").size().to_dict() == {1.0: 2, 2.0: 2, 5.0: 1, 6.0: 2, 7.0: 2, 8.0: 2}
    by = s.set_index(["REF", "visit_idx"])
    assert by.loc[(1.0, 0), "label"] == 0          # 0 + 180 < 250
    assert by.loc[(1.0, 1), "label"] == 1          # 100 + 180 >= 250
    assert by.loc[(5.0, 0), "label"] == 1          # 0 + 180 >= 180  (boundary is inclusive, as in data.py)
    assert (by.loc[[2.0, 6.0, 7.0, 8.0], "label"] == 0).all()
    assert int(s["label"].sum()) == 2
    tr = s[s["split"] == "train"]
    assert (len(tr), int(tr["label"].sum())) == (7, 2)


def test_endpoint_snapshots_c4(toy):
    s = C.endpoint_snapshots(toy, 4)
    assert 8.0 not in set(s["REF"])                            # excluded
    by = s.set_index(["REF", "visit_idx"])
    assert s[s["REF"] == 6.0]["visit_idx"].tolist() == [0]     # event at idx 1 -> only idx 0 eligible
    assert by.loc[(6.0, 0), "label"] == 1                      # 0 + 180 >= 90


def test_endpoint_snapshots_custom_horizon(toy):
    s = C.endpoint_snapshots(toy, 1, k=100).set_index(["REF", "visit_idx"])
    assert s.loc[(1.0, 1), "label"] == 0                        # 100 + 100 < 250
    assert s.loc[(5.0, 0), "label"] == 0                        # 0 + 100 < 180


# --------------------------------------------------------------------------- kaplan-meier
def test_km_cumulative_incidence():
    km = C.km_cumulative_incidence([1, 2, 2, 3], [1, 1, 0, 1])
    assert km["time"].tolist() == [0, 1, 2, 3]
    assert km["at_risk"].tolist() == [4, 4, 3, 1]
    assert km["n_events"].tolist() == [0, 1, 1, 1]
    assert km["survival"].tolist() == pytest.approx([1.0, 0.75, 0.5, 0.0])
    assert km["cum_incidence"].tolist() == pytest.approx([0.0, 0.25, 0.5, 1.0])


def test_km_extends_to_last_censoring_time():
    km = C.km_cumulative_incidence([1, 5], [1, 0])
    assert km["time"].tolist() == [0, 1, 5]
    assert km["cum_incidence"].tolist() == pytest.approx([0.0, 0.5, 0.5])
    assert km["n_events"].tolist() == [0, 1, 0]


def test_km_no_events():
    km = C.km_cumulative_incidence([3, 7], [0, 0])
    assert km["time"].tolist() == [0, 7]
    assert km["cum_incidence"].tolist() == [0.0, 0.0]


def test_km_inputs(toy):
    """At risk = incident + never; duration = event_days or followup_days; event = incident."""
    pat = C.endpoint_patients(toy, 1)
    durations, events = C.km_inputs(pat)
    # patients 3 (prevalent) and 4 (excluded) drop out; the rest keep REF order
    assert durations.tolist() == [250.0, 60.0, 180.0, 90.0, 50.0, 20.0]
    assert events.tolist() == [1, 0, 1, 0, 0, 0]
    assert durations.shape == events.shape


def test_km_landmarks(toy):
    pat = C.endpoint_patients(toy, 1)
    land = C.km_landmarks(*C.km_inputs(pat))
    assert sorted(land) == [180, 365, 730]
    # events at 180 (2 at risk) and 250 (1 at risk); censored at 20, 50, 60, 90
    assert land[180] == pytest.approx(0.5)
    assert land[365] == pytest.approx(1.0)
    assert land[730] == pytest.approx(1.0)


def test_km_ties_match_statsmodels():
    """Values taken from statsmodels SurvfuncRight on the same input (censored at t stay at risk at t)."""
    km = C.km_cumulative_incidence([2, 2, 4, 4, 4, 9], [1, 0, 1, 1, 0, 0])
    assert km["time"].tolist() == [0, 2, 4, 9]
    assert km["at_risk"].tolist() == [6, 6, 4, 1]
    assert km["n_events"].tolist() == [0, 1, 2, 0]
    assert km["survival"].tolist() == pytest.approx([1.0, 0.833333, 0.416667, 0.416667], abs=1e-6)


# --------------------------------------------------------------------------- equality with the evaluation code
@needs_data
def test_snapshots_match_datamodule():
    """Snapshot-for-snapshot equality with the labelling the prognostic evaluation uses.

    Reproduces the call in evaluation_notebooks/metrics.py:171-195. The dataset
    order is groupby("REF") order = ascending REF, visits in order, which is the
    order endpoint_snapshots() returns, so arrays compare elementwise.
    """
    from lightning.pytorch import seed_everything
    from timehealthgan.data import BrainteaserDataModule

    seed_everything(42)
    df = C.load_analysis_cohort()
    dm = BrainteaserDataModule(42, 32, C.DATA_DIR)
    dm.setup("fit")
    for split, dataset in [("train", dm.train_dataset), ("test", dm.test_dataset)]:
        x_s, x_t, lens = dataset[:][0].cpu(), dataset[:][1].cpu(), dataset[:][-1].cpu()
        code_df = dm.sample_to_df(x_s, x_t, lens, transform_categorical=False, transform_continuous=False)
        for e in C.ENDPOINTS:
            ds = dm.df_to_endpoint_tensor_dataset(code_df, C.HORIZON_DAYS, e, scale_time_delta=True)
            s = C.endpoint_snapshots(df[df["split"] == split], e)
            assert len(ds) == len(s), (split, e, len(ds), len(s))
            assert np.array_equal(ds[:][2].numpy(), s["visit_idx"].to_numpy() + 1), (split, e)
            code_labels = ds[:][3].numpy().astype(int)
            mismatch = np.flatnonzero(code_labels != s["label"].to_numpy())
            assert mismatch.size == 0, (split, e, s.iloc[mismatch].assign(code_label=code_labels[mismatch]))


# --------------------------------------------------------------------------- latex helpers (test-side)
def tabular_rows(text: str):
    """Body rows of the (first) tabular/longtable block, or of a bare row block."""
    for env in ("tabular", "longtable"):
        if f"\\begin{{{env}}}" in text:
            text = text.split(f"\\begin{{{env}}}")[1].split(f"\\end{{{env}}}")[0]
            break
    return [ln.strip() for ln in text.splitlines() if ln.strip().endswith("\\\\")]


def assert_latex_rows(text: str, n_cols: int):
    rows = tabular_rows(text)
    assert rows, "no rows found"
    for row in rows:
        if "\\multicolumn" in row:   # spanning header rows carry fewer separators
            continue
        assert row.count("&") == n_cols - 1, row
    assert re.search(r"(?<!\\)%", text) is None, "unescaped % in LaTeX"
    assert text.count("\\begin{") == text.count("\\end{")


# --------------------------------------------------------------------------- table 1 block
def test_temporal_stats_and_frame(toy):
    stats = C.temporal_stats(toy)
    assert [s["label"] for s in stats] == [
        "Visits per patient",
        "Single-visit patients",
        "Follow-up duration (days)",
        "Inter-visit interval (days)",
        "Baseline ALSFRS-R total",
    ]
    frame = C.temporal_stats_frame(stats, cohort="toy")
    assert frame.columns.tolist() == ["cohort", "statistic", "n", "min", "q1", "median", "q3", "max", "count", "pct"]
    visits = frame.set_index("statistic").loc["Visits per patient"]
    assert (visits["n"], visits["min"], visits["median"], visits["max"]) == (8, 1, 2, 4)
    single = frame.set_index("statistic").loc["Single-visit patients"]
    assert (single["count"], single["n"]) == (1, 8) and single["pct"] == pytest.approx(12.5)
    follow = frame.set_index("statistic").loc["Follow-up duration (days)"]
    assert follow["n"] == 7                      # patients with >= 2 visits
    base = frame.set_index("statistic").loc["Baseline ALSFRS-R total"]
    assert base["n"] == 5                        # patients 4, 7, 8 have a missing item at baseline


def test_latex_table1_block(toy):
    text = C.latex_table1_block(C.temporal_stats(toy), n_patients=8, n_visits=17)
    lines = text.splitlines()
    assert lines[0] == "\\multicolumn{3}{l}{\\textbf{Longitudinal Follow-up (N=8 patients, 17 visits)}} \\\\"
    assert lines[1] == " & Visits per patient & Min: 1, Q1: 2, Median: 2, Q3: 2, Max: 4 \\\\"   # n_visits = [4,2,1,2,2,2,2,2]
    # the count row carries its denominator inline, like the distribution rows do
    assert lines[2] == " & Single-visit patients & \\makecell[l]{1 (12.50\\%)\\\\(of N = 8 patients)} \\\\"
    assert lines[3].startswith(" & Follow-up duration (days) & \\makecell[l]{Min: ")
    assert lines[3].endswith("\\\\(n = 7 patients with $\\geq$ 2 visits)} \\\\")
    assert "(n = 9 consecutive visit pairs)" in lines[4]
    assert "(n = 5 patients with all 12 items observed at first visit)" in lines[5]
    assert_latex_rows(text, n_cols=3)
    assert "\\bottomrule" not in text and "\\begin{" not in text


def test_latex_table1_block_cross_checks_its_totals(toy):
    """N and the visit count land in the paper; they must not come from a second source."""
    stats = C.temporal_stats(toy)
    with pytest.raises(AssertionError):
        C.latex_table1_block(stats, n_patients=9, n_visits=17)
    with pytest.raises(AssertionError):
        C.latex_table1_block(stats, n_patients=8, n_visits=18)


# --------------------------------------------------------------------------- endpoint tables
def test_endpoint_summary(toy):
    summary, patients, snapshots = C.endpoint_summary(toy)
    assert set(summary["endpoint"]) == {"C1", "C2", "C3", "C4", "C5"}
    assert set(patients) == set(snapshots) == {1, 2, 3, 4, 5}
    v = lambda stat, split="all", e=1: C.summary_value(summary, e, stat, split)
    assert v("patients_total") == 8
    assert v("patients_observed") == 7 and v("excluded") == 1
    assert (v("prevalent"), v("incident"), v("never")) == (1, 2, 4)
    assert v("ever_critical") == 3                        # prevalent + incident
    assert v("km_cuminc_180") == pytest.approx(0.5)       # events at 180 (2 at risk) and 250 (1)
    assert v("km_cuminc_365") == pytest.approx(1.0)
    assert v("km_cuminc_730") == pytest.approx(1.0)
    assert v("days_to_transition_median") == 215          # median of {250, 180}
    assert v("never_followup_days_median") == 55          # median of {60, 90, 50, 20}
    assert (v("snapshots"), v("positive"), v("negative")) == (11, 2, 9)
    assert (v("snapshots", "train"), v("positive", "train")) == (7, 2)
    assert (v("snapshots", "test"), v("positive", "test")) == (4, 0)
    assert (v("incident", e=4), v("excluded", e=4), v("positive", e=4)) == (1, 1, 1)
    assert v("ever_critical", e=2) == 0                   # P1 = 4 everywhere in the fixture


def test_endpoint_summary_reconciles(toy):
    """The identity the whole table rests on, on the fixture."""
    summary, _, _ = C.endpoint_summary(toy)
    for e in C.ENDPOINTS:
        v = lambda stat, e=e: C.summary_value(summary, e, stat)
        assert v("excluded") + v("prevalent") + v("incident") + v("never") == v("patients_total")
        assert v("prevalent") + v("incident") + v("never") == v("patients_observed")
        assert v("ever_critical") == v("prevalent") + v("incident")
        assert v("positive") + v("negative") == v("snapshots")


@needs_data
def test_endpoint_reconciliation_on_the_real_cohort():
    """Same identity on the cohort the paper reports, for all five endpoints."""
    df = C.load_analysis_cohort()
    summary, _, _ = C.endpoint_summary(df)
    n_patients = int(df["REF"].nunique())
    assert n_patients == 1520
    for e in C.ENDPOINTS:
        v = lambda stat, e=e: C.summary_value(summary, e, stat)
        assert v("patients_total") == n_patients, e
        assert v("excluded") + v("prevalent") + v("incident") + v("never") == n_patients, e
        assert v("prevalent") + v("incident") + v("never") == v("patients_observed"), e
        assert v("ever_critical") == v("prevalent") + v("incident"), e
        assert v("positive") + v("negative") == v("snapshots"), e
        for split in ("train", "test"):
            vs = lambda stat, e=e, split=split: C.summary_value(summary, e, stat, split)
            assert vs("positive") + vs("negative") == vs("snapshots"), (e, split)
        assert (
            C.summary_value(summary, e, "snapshots", "train")
            + C.summary_value(summary, e, "snapshots", "test")
            == v("snapshots")
        ), e
        # the KM landmarks are monotone and bounded
        land = [v(f"km_cuminc_{d}") for d in C.KM_LANDMARK_DAYS]
        assert 0.0 <= land[0] <= land[1] <= land[2] <= 1.0, (e, land)


def test_latex_endpoint_tables(toy):
    summary, _, _ = C.endpoint_summary(toy)
    main = C.latex_endpoint_table(summary)
    assert_latex_rows(main, n_cols=6)
    # the layout the manuscript settled on: a scriptsize tabular at 3pt column padding fits the
    # 390pt text column (378pt), and [!t] because [t] defers the float to the end of the paper
    assert main.startswith("\\begin{table}[!t]\n\\centering\n{\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n")
    assert "\\begin{tabular}{@{}lrrrrr@{}}" in main
    assert "\\end{tabular}}" in main                         # closes the \scriptsize group
    assert " & C1 & C2 & C3 & C4 & C5 \\\\" in main
    assert " & NIV & Comm.\\ device & PEG & Caregiver & Wheelchair \\\\" in main
    assert "\\multicolumn{6}{@{}l}{\\textbf{Patients (N = 8)}} \\\\" in main
    assert "Defining item observed & 7 (87.5\\%) & 8 (100.0\\%) & 8 (100.0\\%) & 7 (87.5\\%) & 8 (100.0\\%) \\\\" in main
    assert "Ever critical & 3 (42.9\\%) & 0 (0.0\\%)" in main
    assert "\\quad at first visit & 1 (14.3\\%) & 0 (0.0\\%)" in main       # prevalent
    assert "\\quad during follow-up & 2 (28.6\\%) & 0 (0.0\\%)" in main     # incident
    assert "Never critical & 4 (57.1\\%) & 8 (100.0\\%)" in main
    assert "Critical during follow-up & 215 [198--232] & " in main   # days to transition, C1: {180, 250}
    assert "Never critical & 55 [42--68] & " in main                 # follow-up, C1: {60, 90, 50, 20}
    assert "By 180 days & 50.0\\% & " in main
    assert "By 1 year & 100.0\\% & " in main
    assert "By 2 years & 100.0\\% & " in main
    assert "\\multicolumn{6}{@{}l}{\\textbf{Snapshots (180-day horizon)}} \\\\" in main
    assert "Eligible & 11 & " in main
    assert "Positive & 2 (18.2\\%) & " in main
    assert "Negative & 9 (81.8\\%) & " in main
    # the caption is emitted with the cohort numbers filled in, so the notebook cell is paste-ready
    assert "\\caption{Clinical endpoint statistics over the 8 patients of the analysis cohort (" in main
    assert "within 180 days.}" in main
    assert main.rstrip().endswith("\\label{table:data.endpoint.statistics}\n\\end{table}")

    split = C.latex_endpoint_split_table(summary)
    assert_latex_rows(split, n_cols=5)
    assert " & \\multicolumn{2}{c}{Train} & \\multicolumn{2}{c}{Test} \\\\" in split
    assert "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}" in split
    assert "Endpoint & Snapshots & Positive & Snapshots & Positive \\\\" in split
    assert "C1 (NIV) & 7 & 2 (28.6\\%) & 4 & 0 (0.0\\%) \\\\" in split
    assert "C2 (Comm.\\ device) & " in split                   # same abbreviation as the endpoint table
    assert "\\caption{Snapshots of the 180-day prognostic task per endpoint and split, " in split
    assert "\\label{table:data.endpoint.split}" in split
