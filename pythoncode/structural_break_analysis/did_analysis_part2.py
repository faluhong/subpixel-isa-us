"""
did_analysis_part2.py — Supplementary Fig. S17, panel (c): robustness & placebo forest plot.

The remaining nine specs are grouped into five clearly separated sections:

    GROUP 1 — benchmark, weighting, division FE, baseline
        1. Main estimate (48 states)
        2. Weighted by state size (1990s IS growth)
        3. Within census divisions (9 divisions x year FE)
        4. 1989-2000 baseline (pre-window shifted before the bubble)

    GROUP 2 — state-specific linear trends
        5. State trends (2001-2007)            [cross-sectional DiD after detrending]

    GROUP 3 — metropolitan-area replication
        6. MSA-level replication                [MSA IS area CSV]

    GROUP 4 — demand-side controls
        7. With demand controls                 [SAINC1 population CSV]

    GROUP 5 — placebo tests
        8. Placebo: 1990s run-up
        9. Placebo: break in 2004

Data sources:
  - State IS growth  : adjusted IS area (m^2 -> km^2/yr), 48 CONUS states, 1989-2020.
  - House prices     : Freddie Mac FMHPI (seasonally adjusted index) -> run-up exposure.
  - MSA IS growth    : results/isp_change_stats/msa_level/
                       msa_m1_is_area_change_adjust_1988_2020.csv (adjusted IS area
                       -> km^2/yr).
  - Population       : data/socio_economic/state_level/SAINC/
                       SAINC1__ALL_AREAS_1929_2023.csv (LineCode 2, "Population").

Outputs:
  - Console summary (every computed spec + intermediate checks).
  - Forest plot of the nine selected specs shown on screen via ``plt.show()``.
    Nothing is written to disk: no CSV tables and no figure files.
"""

import warnings
from pathlib import Path

import matplotlib

# matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

# Reuse the validated data loaders from did_analysis.py (same directory).
from did_analysis import (
    load_state_adjusted_is_area,
    compute_annual_is_growth,
    load_state_house_price_index,
    compute_house_price_runup_exposure,
)

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Paths and constants
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[2]

MSA_IS_AREA_CSV = (
    ROOT / "results" / "isp_change_stats" / "msa_level"
    / "msa_m1_is_area_change_adjust_1988_2020.csv"
)
SAINC1_POPULATION_CSV = (
    ROOT / "data" / "socio_economic" / "state_level" / "SAINC"
    / "SAINC1__ALL_AREAS_1929_2023.csv"
)

FIRST_GROWTH_YEAR = 1989
LAST_GROWTH_YEAR = 2020
REFERENCE_YEAR = 2007
POST_CRISIS_YEAR = 2008

# Exposure columns produced by compute_house_price_runup_exposure(), mapped to the
# reference exposure.csv columns (boom / bust / boom_9000).
EXPOSURE_BOOM = "log_runup_2000_to_peak"        # log(peak[2005-2008] / index[2000])
EXPOSURE_BUST = "log_bust_peak_to_trough"       # log(min[2009-2012] / peak)
EXPOSURE_BOOM_1990S = "log_runup_1990_to_2000"  # log(index[2000] / index[1990])

# Census divisions (9) used for the "division x year" fixed-effects spec. Copied from
# the reference d2_battery.py. DC is absent because the sample is the 48 CONUS states.
CENSUS_DIVISIONS = {
    "New England": "CT ME MA NH RI VT",
    "Mid Atlantic": "NJ NY PA",
    "East North Central": "IL IN MI OH WI",
    "West North Central": "IA KS MN MO NE ND SD",
    "South Atlantic": "DE FL GA MD NC SC VA WV",
    "East South Central": "AL KY MS TN",
    "West South Central": "AR LA OK TX",
    "Mountain": "AZ CO ID MT NV NM UT WY",
    "Pacific": "CA OR WA",
}
DIVISION_BY_STATE = {
    state_code: division
    for division, codes in CENSUS_DIVISIONS.items()
    for state_code in codes.split()
}

# Figure palette (matches d6_fig.py): blue = real specs, orange = placebo specs.
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
BLUE = "#2a78d6"
ORANGE = "#eb6834"


# ============================================================================ #
# SECTION 1 — Data loading
# ============================================================================ #
def load_state_population(state_area_table):
    """Read state population (number of persons) from BEA SAINC1.

    Follows the same logic as `extract_state_population` in
    conus_is_socio_economic/utils_prepare_ard_is_gdp_pop.py: LineCode 2 is the
    "Population (persons)" row; the state name is matched against the state table's
    NAME column (footnote markers such as "Alaska *" are stripped) and mapped to the
    two-letter state code.

    Returns
    -------
    pandas.DataFrame
        ``state_population``: state_code x year (1929..2023), in persons.
    """
    saInc1 = pd.read_csv(SAINC1_POPULATION_CSV, encoding="latin1")
    population_rows = saInc1[saInc1["LineCode"] == 2].copy()

    # Strip BEA footnote markers ("*", trailing whitespace) from the state name.
    population_rows["state_name"] = (
        population_rows["GeoName"].str.replace(r"\s*\*$", "", regex=True).str.strip()
    )

    # NAME -> STUSPS mapping taken from the state IS table (same 49 CONUS units).
    # Note: build it directly from the index and the NAME column instead of
    # reset_index(), because compute_annual_is_growth() renames the (shared) index to
    # "state_code", so the index name is no longer "STUSPS" at this point.
    name_to_state_code = dict(zip(state_area_table["NAME"], state_area_table.index))
    population_rows["state_code"] = population_rows["state_name"].map(name_to_state_code)

    # Drop the United States total and BEA regions, which have no state code.
    population_rows = population_rows.dropna(subset=["state_code"])

    year_columns = [str(year) for year in range(1929, 2024)]
    state_population = population_rows.set_index("state_code")[year_columns].astype(float)
    state_population.columns = state_population.columns.astype(int)
    state_population.index.name = "state_code"
    return state_population


def load_msa_is_growth():
    """Read MSA-level adjusted IS area (long CSV) and convert it to annual IS growth.

    The source CSV is long format: one row per MSA and year pair (1988-1989 ...
    2019-2020), with adjusted IS area (m^2) in ``is_area_year_1_adjust`` and
    ``is_area_year_2_adjust``. We widen it to one column per year (1988..2020) and
    take the year-over-year change, matching the reference ``msa_growth.pkl``.

    Returns
    -------
    pandas.DataFrame
        ``msa_is_growth``: MSA name x year (1989..2020), units km^2/yr.
    """
    long_table = pd.read_csv(MSA_IS_AREA_CSV)

    first_year_area = (
        long_table.loc[
            long_table["year_1"] == FIRST_GROWTH_YEAR - 1,
            ["NAME", "is_area_year_1_adjust"],
        ]
        .rename(columns={"is_area_year_1_adjust": f"is_area_{FIRST_GROWTH_YEAR - 1}"})
        .drop_duplicates(subset="NAME")
        .set_index("NAME")
    )
    later_year_area = (
        long_table.pivot(index="NAME", columns="year_2", values="is_area_year_2_adjust")
        .add_prefix("is_area_")
        .astype(float)
    )
    msa_area_by_year = first_year_area.join(later_year_area, how="outer")

    msa_is_growth = msa_area_by_year.diff(axis=1).iloc[:, 1:] / 1e6
    msa_is_growth.columns = np.arange(FIRST_GROWTH_YEAR, LAST_GROWTH_YEAR + 1)
    msa_is_growth.index.name = "msa_name"
    return msa_is_growth.astype(float)


# ============================================================================ #
# SECTION 2 — Estimation helpers
# ============================================================================ #
def standardize(series):
    """Standardize a Series to zero mean / unit variance (z-score)."""
    return (series - series.mean()) / series.std()


def build_panel(annual_is_growth_by_state, exposure, outcome="log",
                exposure_column=EXPOSURE_BOOM, first_year=2001):
    """Build the state-year panel used by the panel DiD specs.

    Parameters
    ----------
    outcome : {"log", "ratio"}
        "log" -> log annual IS growth (the main outcome);
        "ratio" -> IS growth divided by the state's 1989-2000 mean (unused here).
    exposure_column : the raw (un-standardised) run-up column to expose on.
    first_year : first year kept in the panel.

    Returns
    -------
    outcome_by_year : DataFrame (states x years)
    exposure_z : Series (state -> standardized exposure)
    state_weight : Series (state -> mean 1989-2000 IS growth, a state-size proxy)
    """
    growth = annual_is_growth_by_state.loc[:, first_year:LAST_GROWTH_YEAR]
    if outcome == "log":
        outcome_by_year = np.log(growth)
    elif outcome == "ratio":
        baseline_mean = annual_is_growth_by_state.loc[:, 1989:2000].mean(axis=1)
        outcome_by_year = growth.div(baseline_mean, axis=0)
    else:
        raise ValueError(f"unknown outcome: {outcome}")

    raw_exposure = exposure[exposure_column]
    exposure_z = (raw_exposure - raw_exposure.mean()) / raw_exposure.std()

    state_weight = annual_is_growth_by_state.loc[:, 1989:2000].mean(axis=1)
    return outcome_by_year, exposure_z, state_weight


def estimate_two_way_did(outcome_by_year, exposure_z, sample_weight=None,
                         group_by_state=None, post_year=POST_CRISIS_YEAR):
    """Two-way fixed-effects DiD via a within transformation (port of the reference
    ``did()`` in d2_battery.py).

    Removes state fixed effects (unweighted within-state demeaning) and either year
    fixed effects or, when ``group_by_state`` is given, ``group x year`` fixed effects
    (weighted within-group demeaning). Standard errors are clustered by state.

    Returns
    -------
    (coefficient, standard_error) : both in log units on ``exposure_z``.
    """
    years = outcome_by_year.columns.values
    post_indicator = (years >= post_year).astype(float)

    weights = (
        np.ones(len(outcome_by_year))
        if sample_weight is None
        else sample_weight.loc[outcome_by_year.index].values
    )
    group_ids = (
        np.zeros(len(outcome_by_year), int)
        if group_by_state is None
        else pd.factorize(pd.Series(outcome_by_year.index).map(group_by_state))[0]
    )

    def demean_within(matrix):
        """Demean by state FE, then by (group x) year FE (weighted within group)."""
        state_demeaned = matrix - matrix.mean(axis=1, keepdims=True)
        out = state_demeaned.copy()
        for group_id in np.unique(group_ids):
            mask = group_ids == group_id
            weighted_year_mean = (
                (state_demeaned[mask] * weights[mask, None]).sum(axis=0, keepdims=True)
                / weights[mask].sum()
            )
            out[mask] = state_demeaned[mask] - weighted_year_mean
        return out

    demeaned_outcome = demean_within(outcome_by_year.values)

    def regress_on(zz):
        treatment_matrix = demean_within(np.outer(zz, post_indicator))
        weight_matrix = weights[:, None]
        beta = (weight_matrix * treatment_matrix * demeaned_outcome).sum() / (
            weight_matrix * treatment_matrix * treatment_matrix
        ).sum()
        return beta, treatment_matrix

    coefficient, treatment_matrix = regress_on(exposure_z.loc[outcome_by_year.index].values)
    residuals = demeaned_outcome - coefficient * treatment_matrix

    weight_matrix = weights[:, None]
    score = (weight_matrix * treatment_matrix * residuals).sum(axis=1)
    n_states = len(outcome_by_year)
    clustered_se = (
        np.sqrt((score ** 2).sum())
        / (weight_matrix * treatment_matrix * treatment_matrix).sum()
        * np.sqrt(n_states / (n_states - 1))
    )
    return coefficient, clustered_se


def estimate_cross_sectional_did(post_minus_pre_change, exposure_z):
    """Cross-sectional two-period DiD: regress the state's post-minus-pre change in log
    IS growth on the exposure (HC1 robust SE). Port of ``did_cs()`` in d4_trend_msa.py.

    Returns (coefficient, standard_error) in log units.
    """
    model = sm.OLS(
        post_minus_pre_change, sm.add_constant(exposure_z.loc[post_minus_pre_change.index])
    ).fit(cov_type="HC1")
    return model.params.iloc[1], model.bse.iloc[1]


# ============================================================================ #
# SECTION 3 — GROUP 1: benchmark, weighting, division FE, baseline
# ============================================================================ #
def run_group1(annual_is_growth_by_state, exposure, battery):
    """Main estimate and the three specification-swap robustness checks."""

    # 1. Main estimate (48 states, log growth, post = year >= 2008) ----------
    outcome_by_year, exposure_z, state_weight = build_panel(annual_is_growth_by_state, exposure)
    coef, se = estimate_two_way_did(outcome_by_year, exposure_z)
    battery.append(dict(spec="Main estimate (48 states)", coef=100 * coef, se=100 * se,
                        n=len(outcome_by_year), in_forest=True, placebo=False))

    # 2. Weighted by state size (1990s IS growth) ----------------------------
    coef, se = estimate_two_way_did(outcome_by_year, exposure_z, sample_weight=state_weight)
    battery.append(dict(spec="Weighted by state size (1990s IS growth)", coef=100 * coef,
                        se=100 * se, n=len(outcome_by_year), in_forest=True, placebo=False))

    # 3. Within census divisions (9 divisions x year FE) FE: Fixed Effect ---------------------
    coef, se = estimate_two_way_did(outcome_by_year, exposure_z, group_by_state=DIVISION_BY_STATE)
    battery.append(dict(spec="Within census divisions (9 divisions x year FE)",
                        coef=100 * coef, se=100 * se, n=len(outcome_by_year),
                        in_forest=True, placebo=False))

    # 4. 1989-2000 baseline (pre-window shifted before the bubble) -----------
    outcome_full, exposure_z_full, _ = build_panel(
        annual_is_growth_by_state, exposure, first_year=FIRST_GROWTH_YEAR
    )
    # Keep pre = 1989-2000 and post = 2008-2020, dropping the in-bubble 2001-2007.
    outcome_shifted = outcome_full.loc[
        :, [c for c in outcome_full.columns if c <= 2000 or c >= POST_CRISIS_YEAR]
    ]
    coef, se = estimate_two_way_did(outcome_shifted, exposure_z_full)
    battery.append(dict(spec="1989-2000 baseline", coef=100 * coef, se=100 * se,
                        n=len(outcome_shifted), in_forest=True, placebo=False))


# ============================================================================ #
# SECTION 4 — GROUP 2: state-specific linear trends
# ============================================================================ #
def run_group2(annual_is_growth_by_state, exposure, battery):
    """Remove a state-specific linear pre-trend (fitted on 2001-2007) and re-estimate.

    This attacks the parallel-trends assumption directly: if high-run-up states had a
    different IS-growth slope already before the crisis, detrending should change the
    estimate.

    Cross-sectional two-period DiD on the detrended post-pre change.
    """
    log_growth = np.log(annual_is_growth_by_state.loc[:, FIRST_GROWTH_YEAR:LAST_GROWTH_YEAR])
    pre_trend_years = np.arange(2001, 2008)
    all_years = log_growth.columns.values.astype(float)

    detrended = log_growth.copy()
    for state in log_growth.index:
        trend_slope_intercept = np.polyfit(
            pre_trend_years, log_growth.loc[state, 2001:2007].values, 1
        )
        detrended.loc[state] = log_growth.loc[state] - np.polyval(trend_slope_intercept, all_years)

    post_minus_pre = (
        detrended.loc[:, 2008:2020].mean(axis=1) - detrended.loc[:, 2001:2007].mean(axis=1)
    )
    exposure_z = standardize(exposure[EXPOSURE_BOOM])
    coef, se = estimate_cross_sectional_did(post_minus_pre, exposure_z)
    battery.append(dict(spec="State trends (2001-2007)", coef=100 * coef, se=100 * se,
                        n=len(post_minus_pre), in_forest=True, placebo=False))


# ============================================================================ #
# SECTION 5 — GROUP 3: metropolitan-area replication
# ============================================================================ #
def run_group3(annual_is_growth_by_state, exposure, msa_is_growth, battery):
    """Re-run the DiD at the MSA level (exposure taken from the host state).

    Checks that the state-level result is not an artefact of aggregation. Standard
    errors are clustered by state. Both an unweighted and a pre-crisis-size-weighted
    version are computed; the unweighted one feeds the forest plot.
    """
    # Host state of each MSA, parsed from the "City, ST" name.
    msa_state = msa_is_growth.index.to_series().str.extract(r", ([A-Z]{2})")[0]
    keep = msa_state.isin(annual_is_growth_by_state.index)
    msa_is_growth = msa_is_growth[keep]
    msa_state = msa_state[keep]

    # Drop MSAs with any non-positive growth over 2001-2020 (log outcome undefined).
    positive_growth = (msa_is_growth.loc[:, 2001:2020] > 0).all(axis=1)
    msa_is_growth = msa_is_growth[positive_growth]
    msa_state = msa_state[positive_growth]

    log_growth = np.log(msa_is_growth.loc[:, 2001:2020])
    panel = log_growth.stack().rename("log_growth").reset_index()
    panel.columns = ["msa", "year", "log_growth"]
    panel["state"] = panel["msa"].map(dict(zip(msa_is_growth.index, msa_state.values)))
    panel["runup_z"] = panel["state"].map(standardize(exposure[EXPOSURE_BOOM]))
    panel["runup_z_post"] = panel["runup_z"] * (panel["year"] >= POST_CRISIS_YEAR).astype(float)

    formula = "log_growth ~ runup_z_post + C(msa) + C(year)"

    unweighted = smf.ols(formula, panel).fit(
        cov_type="cluster", cov_kwds={"groups": panel["state"]}
    )
    battery.append(dict(spec="MSA replication (unweighted)", coef=100 * unweighted.params["runup_z_post"],
                        se=100 * unweighted.bse["runup_z_post"], n=panel["msa"].nunique(),
                        in_forest=True, placebo=False))

    panel["weight"] = panel["msa"].map(msa_is_growth.loc[:, 2001:2007].mean(axis=1))
    weighted = smf.wls(formula, panel, weights=panel["weight"]).fit(
        cov_type="cluster", cov_kwds={"groups": panel["state"]}
    )
    battery.append(dict(spec="MSA replication (weighted by pre-crisis IS growth)",
                        coef=100 * weighted.params["runup_z_post"],
                        se=100 * weighted.bse["runup_z_post"], n=panel["msa"].nunique(),
                        in_forest=False, placebo=False))


# ============================================================================ #
# SECTION 6 — GROUP 4: demand-side controls
# ============================================================================ #
def run_group4(annual_is_growth_by_state, exposure, state_population, battery):
    """Add demand-side controls (population growth) and a mean-reversion control.

    Addresses omitted-variable bias: the run-up might proxy for population/economic
    demand, which moves IS growth and house prices simultaneously. Controlling for
    population growth tests whether the run-up has an independent effect.
    """
    log_growth = np.log(annual_is_growth_by_state.loc[:, 2001:2020])
    panel = log_growth.stack().rename("log_growth").reset_index()
    panel.columns = ["state", "year", "log_growth"]

    controls = pd.DataFrame({
        "runup_z": standardize(exposure[EXPOSURE_BOOM]),
        "own_is_boom": standardize(
            np.log(
                annual_is_growth_by_state.loc[:, 2001:2007].mean(axis=1)
                / annual_is_growth_by_state.loc[:, 1989:2000].mean(axis=1)
            )
        ),
        "pop_growth_1990_2000": standardize(
            np.log(state_population[2000] / state_population[1990])
        ),
        "pop_growth_2000_2007": standardize(
            np.log(state_population[2007] / state_population[2000])
        ),
    })
    panel = panel.merge(controls, left_on="state", right_index=True)
    panel["post"] = (panel["year"] >= POST_CRISIS_YEAR).astype(float)
    for name in controls.columns:
        panel[f"{name}_post"] = panel[name] * panel["post"]

    # Each control (interacted with post) is added one at a time, then all together.
    control_specs = {
        "Demand controls: none (recheck)": "runup_z_post",
        "Demand controls: + own IS boom (mean reversion)": "runup_z_post + own_is_boom_post",
        "Demand controls: + population growth 1990-2000": "runup_z_post + pop_growth_1990_2000_post",
        "Demand controls: + population growth 2000-2007": "runup_z_post + pop_growth_2000_2007_post",
        "Demand controls: all (mean reversion + population)": (
            "runup_z_post + own_is_boom_post + pop_growth_1990_2000_post + pop_growth_2000_2007_post"
        ),
    }
    for label, rhs in control_specs.items():
        model = smf.ols(f"log_growth ~ {rhs} + C(state) + C(year)", panel).fit(
            cov_type="cluster", cov_kwds={"groups": panel["state"]}
        )
        in_forest = label == "Demand controls: all (mean reversion + population)"
        battery.append(dict(spec=label, coef=100 * model.params["runup_z_post"],
                            se=100 * model.bse["runup_z_post"],
                            n=panel["state"].nunique(), in_forest=in_forest, placebo=False))


# ============================================================================ #
# SECTION 7 — GROUP 5: placebo tests
# ============================================================================ #
def run_group5(annual_is_growth_by_state, exposure, battery):
    """Placebo tests: a fake exposure and a fake break date."""

    # 8. Placebo exposure: the 1990s run-up should NOT predict the post-2008 drop.
    outcome_by_year, exposure_z_1990s, _ = build_panel(
        annual_is_growth_by_state, exposure, exposure_column=EXPOSURE_BOOM_1990S
    )
    coef, se = estimate_two_way_did(outcome_by_year, exposure_z_1990s)
    battery.append(dict(spec="Placebo: 1990s run-up", coef=100 * coef, se=100 * se,
                        n=len(outcome_by_year), in_forest=True, placebo=True))

    # 9. Placebo date: pretend the break happened in 2004, within the pre-period only.
    outcome_by_year, exposure_z, _ = build_panel(annual_is_growth_by_state, exposure)
    outcome_pre_only = outcome_by_year.loc[:, 2001:2007]
    coef, se = estimate_two_way_did(outcome_pre_only, exposure_z, post_year=2004)
    battery.append(dict(spec="Placebo: break in 2004", coef=100 * coef, se=100 * se,
                        n=len(outcome_pre_only), in_forest=True, placebo=True))


# ============================================================================ #
# SECTION 8 — Assemble results and draw the forest plot
# ============================================================================ #
FOREST_ORDER = [
    "Main estimate (48 states)",
    "Weighted by state size (1990s IS growth)",
    "Within census divisions (9 divisions x year FE)",
    "1989-2000 baseline",
    "State trends (2001-2007)",
    "MSA replication (unweighted)",
    "Demand controls: all (mean reversion + population)",
    "Placebo: 1990s run-up",
    "Placebo: break in 2004",
]
FOREST_LABELS = {
    "Main estimate (48 states)": "Main estimate (48 states)",
    "Weighted by state size (1990s IS growth)": "Weighted by state size",
    "Within census divisions (9 divisions x year FE)": "Within census divisions",
    "1989-2000 baseline": "1989-2000 baseline",
    "State trends (2001-2007)": "State trends (2001-2007)",
    "MSA replication (unweighted)": "Metropolitan areas",
    "Demand controls: all (mean reversion + population)": "With demand controls",
    "Placebo: 1990s run-up": "Placebo: 1990s run-up",
    "Placebo: break in 2004": "Placebo: break in 2004",
}


def draw_forest_plot(forest_rows):
    """Draw and show the robustness/placebo forest plot (panel c styling of d6_fig.py)."""
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 16,
        "axes.edgecolor": INK2,
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.linewidth": 1.1,
    })

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.spines[["top", "right"]].set_visible(True)
    ax.grid(True, color=GRID, lw=0.5, axis="x")
    ax.set_axisbelow(True)

    n_rows = len(forest_rows)
    for i, (label, coef, se, is_placebo) in enumerate(forest_rows):
        color = ORANGE if is_placebo else BLUE
        y_position = n_rows - 1 - i  # main estimate at the top
        ax.plot([coef - 1.96 * se, coef + 1.96 * se], [y_position, y_position],
                color=color, lw=2.0)
        ax.plot(coef, y_position, "o", color=color, ms=10, mec="white", mew=0.6)

    ax.axvline(0, color=INK2, lw=1.0)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([row[0] for row in forest_rows][::-1], fontsize=13)
    ax.set_xlabel("Effect of 1 standard deviation run-up after 2008 (%)")
    ax.set_xlim(-32, 12)
    ax.set_ylim(-0.6, n_rows - 0.4)

    legend_handles = [
        matplotlib.lines.Line2D(
            [], [], color=BLUE, marker="o", lw=1.6, ms=8,
            mec="white", mew=0.6, label="Robustness checks",
        ),
        matplotlib.lines.Line2D(
            [], [], color=ORANGE, marker="o", lw=1.6, ms=8,
            mec="white", mew=0.6, label="Placebo tests",
        ),
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="best", fontsize=15)

    fig.tight_layout()
    plt.show()



# def main():
if __name__ == "__main__":

    # ---- data ---------------------------------------------------------------
    state_area_table = load_state_adjusted_is_area()
    annual_is_growth_by_state = compute_annual_is_growth(state_area_table).drop(index="DC")
    annual_house_price_index = load_state_house_price_index()
    exposure = compute_house_price_runup_exposure(
        annual_house_price_index, annual_is_growth_by_state.index
    )
    state_population = load_state_population(state_area_table).reindex(
        annual_is_growth_by_state.index
    )
    msa_is_growth = load_msa_is_growth()

    battery = []

    # ---- run each group -----------------------------------------------------
    run_group1(annual_is_growth_by_state, exposure, battery)
    run_group2(annual_is_growth_by_state, exposure, battery)
    run_group3(annual_is_growth_by_state, exposure, msa_is_growth, battery)
    run_group4(annual_is_growth_by_state, exposure, state_population, battery)
    run_group5(annual_is_growth_by_state, exposure, battery)

    battery_df = pd.DataFrame(battery)

    # ---- console summary ----------------------------------------------------
    print("=" * 88)
    print("Robustness / placebo battery (log points, negative = larger drop)")
    print("=" * 88)
    summary = battery_df[["spec", "coef", "se", "n"]].round(2)
    print(summary.to_string(index=False))
    print("=" * 88)

    # ---- forest plot (the 9 selected rows) ----------------------------------
    forest_rows = []
    for spec_name in FOREST_ORDER:
        row = battery_df[battery_df["spec"] == spec_name].iloc[0]
        forest_rows.append((
            FOREST_LABELS[spec_name],
            row["coef"],
            row["se"],
            row["placebo"],
        ))

    # Replace the generic "Metropolitan areas" label with the actual MSA count.
    msa_n = battery_df[battery_df["spec"] == "MSA replication (unweighted)"].iloc[0]["n"]
    forest_rows[5] = (f"{int(msa_n)} metropolitan areas",) + forest_rows[5][1:]

    draw_forest_plot(forest_rows)

    # ---- outputs ------------------------------------------------------------
    # Nothing is written to disk: the summary above is printed and the forest
    # plot is only shown on screen (plt.show()).






