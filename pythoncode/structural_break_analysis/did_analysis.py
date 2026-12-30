"""
Difference-in-differences (DiD) analysis of state-level impervious-surface (IS) growth on the pre-crisis house-price run-up.

Reproduces Supplementary Fig. S17 (panels a and b) and the main DiD estimate from the
R1 revision, using the local data:
  - House prices : Freddie Mac FMHPI (seasonally adjusted index), from
                   data/census/Freddie_Mac_House_Price_Index/fmhpi_master_file.csv
  - IS growth    : "adjusted area" of impervious surface (m^2 -> km^2/yr), from
                   results/isp_change_stats/state_level/
                   state_is_area_change_adjust_cluster_1988_2020.csv

Reference implementation (for the port):
  - R1_update/analysis2/b1_did.py          (exposure construction + pooled DiD)
  - R1_update/analysis4/d1_event.py        (event study)
  - R1_update/analysis4/d6_fig.py          (Supplementary Fig. S17)

Outputs:
  - Console summary of the main DiD estimate and run-up tercile sizes.
  - Two figures shown on screen via ``plt.show()`` (event study, panel a;
    run-up terciles, panel b). Nothing is written to disk: no CSV tables and no
    figure files.
"""

import warnings
from pathlib import Path

import matplotlib
# matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Paths and constants
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[2]

STATE_IS_AREA_CSV = (
    ROOT / "results" / "isp_change_stats" / "state_level"
    / "state_is_area_change_adjust_cluster_1988_2020.csv"
)
FMHPI_MASTER_CSV = (
    ROOT / "data" / "census" / "Freddie_Mac_House_Price_Index" / "fmhpi_master_file.csv"
)

# Analysis period: annual IS growth is the year-over-year change of IS area, so the
# first growth year (1989) is the change from 1988 to 1989, matching the reference
# `state_growth.pkl` (49 units x 1989..2020, km2/yr).
FIRST_GROWTH_YEAR = 1989
LAST_GROWTH_YEAR = 2020
IS_AREA_START_YEAR = 1988  # first IS-area year used to build the growth series

REFERENCE_YEAR = 2007      # event-study reference year (pre-crisis)
POST_CRISIS_YEAR = 2008    # post = 1[year >= POST_CRISIS_YEAR]

# Freddie Mac publishes both a non-seasonally-adjusted (NSA) and a seasonally-adjusted
# (SA) index. The reference `state_hpi.csv` used the seasonally adjusted series, so we
# reproduce it with `Index_SA`.
HOUSE_PRICE_INDEX_COLUMN = "Index_SA"

# House-price run-up is measured from 2000 to the peak observed over 2005-2008.
RUNUP_BASE_YEAR = 2000
RUNUP_PEAK_START = 2005
RUNUP_PEAK_END = 2008
BUST_TROUGH_START = 2009
BUST_TROUGH_END = 2012
EARLIER_RUNUP_START = 1990  # for the 1990s run-up (placebo, used in a later step)

# Figure style (matches the reference d6_fig.py).
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
BLUE = "#2a78d6"
ORANGE = "#e8890c"  # 2008 crisis boundary line
TERCILE_COLORS = ["#9cc3f0", "#2a78d6", "#0f3f7d"]


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_state_adjusted_is_area():
    """Read the adjusted state-level IS area table and widen it to one column per year.

    The source CSV is long format: one row per state and year pair (1988-1989 ...
    2019-2020), with adjusted IS area (m^2) in ``is_area_year_1_adjust`` and
    ``is_area_year_2_adjust``. We take ``year_2`` -> ``is_area_year_2_adjust`` for
    1989..2020 and fill 1988 from the ``year_1`` rows.

    Returns
    -------
    pandas.DataFrame
        Indexed by the two-letter state code (``STUSPS``) with one ``is_area_YYYY``
        column (square metres) per year, 1988..2020, and the state ``NAME`` column.
    """
    long_table = pd.read_csv(STATE_IS_AREA_CSV)

    first_year_area = (
        long_table.loc[
            long_table["year_1"] == IS_AREA_START_YEAR,
            ["STUSPS", "NAME", "is_area_year_1_adjust"],
        ]
        .rename(columns={"is_area_year_1_adjust": f"is_area_{IS_AREA_START_YEAR}"})
        .drop_duplicates(subset="STUSPS")
        .set_index("STUSPS")
    )
    later_year_area = (
        long_table.pivot(index="STUSPS", columns="year_2", values="is_area_year_2_adjust")
        .add_prefix("is_area_")
        .astype(float)
    )

    state_area_table = first_year_area.join(later_year_area, how="outer")
    state_area_table.index.name = "STUSPS"
    return state_area_table


def compute_annual_is_growth(state_area_table):
    """Convert cumulative IS area (m^2) into annual IS growth (km^2/yr).

    The growth value of year t is ``is_area[t] - is_area[t-1]`` (the annual net IS
    change), matching the reference ``state_growth.pkl``.

    Returns
    -------
    pandas.DataFrame
        ``annual_is_growth_by_state``: states x years (1989..2020), units km^2/yr.
    """
    is_area_by_year = state_area_table.filter(regex=r"^is_area_\d+$")
    # .copy() detaches the (otherwise shared) index so that renaming it below does not
    # mutate the caller's `state_area_table` index name.
    annual_is_growth = (is_area_by_year.diff(axis=1).iloc[:, 1:] / 1e6).copy()
    annual_is_growth.columns = np.arange(FIRST_GROWTH_YEAR, LAST_GROWTH_YEAR + 1)
    annual_is_growth.index.name = "state_code"
    return annual_is_growth.astype(float)


def load_state_house_price_index():
    """Read the Freddie Mac FMHPI and build an annual (state x year) price index.

    Uses the seasonally adjusted index (``Index_SA``) for the ``State`` rows only and
    averages over the 12 months of each year, exactly as the reference does
    (``groupby(['state', 'year']).mean()``).

    Returns
    -------
    pandas.DataFrame
        ``annual_house_price_index``: state code x year (1975..most recent).
    """
    master_file = pd.read_csv(FMHPI_MASTER_CSV, low_memory=False)
    state_rows = master_file[master_file["GEO_Type"] == "State"].copy()
    state_rows = state_rows.rename(
        columns={
            "Year": "year",
            "Month": "month",
            "GEO_Name": "state_code",
            HOUSE_PRICE_INDEX_COLUMN: "price_index",
        }
    )
    annual_house_price_index = (
        state_rows.groupby(["state_code", "year"])["price_index"].mean().unstack()
    )
    annual_house_price_index.index.name = "state_code"
    annual_house_price_index.columns.name = "year"
    return annual_house_price_index


# --------------------------------------------------------------------------- #
# Exposure construction
# --------------------------------------------------------------------------- #
def compute_house_price_runup_exposure(annual_house_price_index, state_codes):
    """Build the house-price run-up exposure for the requested states.

    Three log exposures are computed:
      - ``log_runup_2000_to_peak`` : log(peak[2005-2008] / index[2000])
      - ``log_bust_peak_to_trough``: log(min[2009-2012] / peak)
      - ``log_runup_1990_to_2000`` : log(index[2000] / index[1990])
    and the main exposure is standardised to ``standardized_runup`` (z-score).

    Parameters
    ----------
    annual_house_price_index : pandas.DataFrame
        state x year price index.
    state_codes : array-like
        Two-letter state codes to keep (aligned with the IS data).

    Returns
    -------
    pandas.DataFrame
        ``house_price_runup_exposure`` indexed by state code.
    """
    peak_price_index = annual_house_price_index.loc[:, RUNUP_PEAK_START:RUNUP_PEAK_END].max(axis=1)
    trough_price_index = annual_house_price_index.loc[:, BUST_TROUGH_START:BUST_TROUGH_END].min(axis=1)

    exposure = pd.DataFrame(
        {
            "log_runup_2000_to_peak": np.log(
                peak_price_index / annual_house_price_index[RUNUP_BASE_YEAR]
            ),
            "log_bust_peak_to_trough": np.log(trough_price_index / peak_price_index),
            "log_runup_1990_to_2000": np.log(
                annual_house_price_index[RUNUP_BASE_YEAR]
                / annual_house_price_index[EARLIER_RUNUP_START]
            ),
        }
    )
    exposure = exposure.reindex(state_codes)
    exposure["standardized_runup"] = (
        exposure["log_runup_2000_to_peak"] - exposure["log_runup_2000_to_peak"].mean()
    ) / exposure["log_runup_2000_to_peak"].std()
    exposure.index.name = "state_code"
    return exposure


# --------------------------------------------------------------------------- #
# Regression helpers
# --------------------------------------------------------------------------- #
def build_log_growth_panel(annual_is_growth_by_state, house_price_runup_exposure):
    """Stack the log IS growth into a long panel and merge the run-up exposure.

    Returns a long table with columns
    ``state_code``, ``year``, ``log_is_growth``, ``standardized_runup``.
    """
    log_is_growth_by_state = np.log(annual_is_growth_by_state)
    panel = log_is_growth_by_state.stack().rename("log_is_growth").reset_index()
    panel.columns = ["state_code", "year", "log_is_growth"]
    panel["standardized_runup"] = panel["state_code"].map(
        house_price_runup_exposure["standardized_runup"]
    )
    return panel


def run_event_study(panel):
    """Estimate the year-by-year effect of the run-up (event study).

    Reference year is ``REFERENCE_YEAR`` (2007); state and year fixed effects are
    included and standard errors are clustered by state.

    Returns
    -------
    pandas.DataFrame
        ``event_study_year_effects`` with one row per year and columns for the
        coefficient and standard error (in log points, x100) and the 95% CI.
    """
    years = np.arange(FIRST_GROWTH_YEAR, LAST_GROWTH_YEAR + 1)
    interaction_terms = []
    for year in years:
        if year == REFERENCE_YEAR:
            continue
        term = f"runup_z_x_{year}"
        panel[term] = panel["standardized_runup"] * (panel["year"] == year).astype(float)
        interaction_terms.append(term)

    formula = "log_is_growth ~ " + " + ".join(interaction_terms) + " + C(state_code) + C(year)"
    model = smf.ols(formula, panel).fit(
        cov_type="cluster", cov_kwds={"groups": panel["state_code"]}
    )

    rows = []
    for year in years:
        if year == REFERENCE_YEAR:
            coefficient, std_error = 0.0, 0.0
        else:
            term = f"runup_z_x_{year}"
            coefficient, std_error = model.params[term], model.bse[term]
        rows.append({"year": int(year), "coefficient": coefficient, "std_error": std_error})

    event_study = pd.DataFrame(rows)
    event_study["coefficient_log_points"] = 100.0 * event_study["coefficient"]
    event_study["std_error_log_points"] = 100.0 * event_study["std_error"]
    event_study["ci_lower"] = (
        event_study["coefficient_log_points"] - 1.96 * event_study["std_error_log_points"]
    )
    event_study["ci_upper"] = (
        event_study["coefficient_log_points"] + 1.96 * event_study["std_error_log_points"]
    )
    return event_study


def run_main_did(panel):
    """Estimate the pooled main DiD coefficient (run-up x post-crisis).

    Outcome is log IS growth; ``post_crisis = 1[year >= POST_CRISIS_YEAR]``;
    state and year fixed effects with standard errors clustered by state.

    Returns
    -------
    pandas.DataFrame
        A single-row table with the raw coefficient, its standard error, p-value and
        the same effect expressed in log points (x100) and percent (exp(b)-1).
    """
    panel["post_crisis"] = (panel["year"] >= POST_CRISIS_YEAR).astype(float)
    panel["runup_z_x_post_crisis"] = panel["standardized_runup"] * panel["post_crisis"]

    model = smf.ols(
        "log_is_growth ~ runup_z_x_post_crisis + C(state_code) + C(year)", panel
    ).fit(cov_type="cluster", cov_kwds={"groups": panel["state_code"]})

    coefficient = model.params["runup_z_x_post_crisis"]
    std_error = model.bse["runup_z_x_post_crisis"]
    p_value = model.pvalues["runup_z_x_post_crisis"]

    return pd.DataFrame(
        [
            {
                "coefficient": coefficient,
                "std_error": std_error,
                "p_value": p_value,
                "effect_log_points": 100.0 * coefficient,
                "effect_percent": 100.0 * (np.exp(coefficient) - 1.0),
                "n_states": panel["state_code"].nunique(),
                "n_observations": len(panel),
            }
        ]
    )


def compute_is_growth_by_tercile(annual_is_growth_by_state, house_price_runup_exposure):
    """Split states into run-up terciles and aggregate (non-log) IS growth.

    For each tercile the states' raw IS growth (km^2/yr) is summed across states and
    normalised so the 2001-2007 mean equals 100 (matching the reference panel b).

    Returns
    -------
    growth_by_tercile : dict of str -> pandas.Series (indexed by year)
    tercile_counts : pandas.Series (tercile -> number of states)
    """
    runup = house_price_runup_exposure["log_runup_2000_to_peak"]
    tercile = pd.qcut(runup, 3, labels=["low", "mid", "high"])
    tercile_counts = tercile.value_counts().reindex(["low", "mid", "high"])

    growth_by_tercile = {}
    for label in ["low", "mid", "high"]:
        states_in_tercile = tercile[tercile == label].index
        aggregated_growth = annual_is_growth_by_state.loc[states_in_tercile].sum(axis=0)
        growth_by_tercile[label] = (
            100.0 * aggregated_growth / aggregated_growth.loc[2001:2007].mean()
        )
    return growth_by_tercile, tercile_counts


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def configure_style():
    """Shared figure style: Arial throughout, black axis colours."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "font.size": 11,
            "axes.labelsize": 11,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "text.color": "black",
            "axes.edgecolor": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "axes.linewidth": 0.7,
        }
    )


def style_axis(ax):
    """Closed axis frame (all four spines) with light gridlines."""
    ax.spines[["top", "right"]].set_visible(True)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def apply_two_digit_year_ticks(ax):
    """Relabel x-axis years as two digits (e.g. 2008 -> 08), every two years."""
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x) % 100:02d}")
    )


def plot_house_price_runup(event_study):
    """Draw and show the house-price run-up event study (panel a)."""
    configure_style()

    fig, ax = plt.subplots(figsize=(5.5, 4))
    style_axis(ax)

    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(2007.5, color=ORANGE, ls="--", lw=2.0)
    ax.fill_between(
        event_study["year"],
        event_study["ci_lower"],
        event_study["ci_upper"],
        color=BLUE,
        alpha=0.18,
        lw=0,
    )
    ax.plot(
        event_study["year"],
        event_study["coefficient_log_points"],
        "-o",
        color=BLUE,
        ms=4,
        lw=1.6,
        mec="white",
        mew=0.5,
    )
    ax.set_ylim(-40, 30)
    ax.set_ylabel("Effect of 1 standard deviation larger run-up (%)")
    ax.set_xlabel("Year")
    apply_two_digit_year_ticks(ax)
    plt.show()


def plot_is_growth_grouped_by_states(growth_by_tercile, tercile_counts):
    """Draw and show IS growth grouped by run-up terciles (panel b)."""
    configure_style()

    fig, ax = plt.subplots(figsize=(5.5, 4))
    style_axis(ax)

    tercile_labels = {
        "low": "Smallest run-ups",
        "mid": "Middle",
        "high": "Largest run-ups",
    }
    for label, color in zip(["low", "mid", "high"], TERCILE_COLORS):
        series = growth_by_tercile[label]
        ax.plot(
            series.index,
            series.values,
            "-",
            color=color,
            lw=2,
            label=f"{tercile_labels[label]} ({int(tercile_counts[label])} states)",
        )
    ax.axhline(100, color=INK2, lw=0.8)
    ax.axvline(2007.5, color=ORANGE, ls="--", lw=2.0)
    ax.legend(frameon=False, fontsize=10, loc="lower left")
    ax.set_ylim(0, 130)
    ax.set_ylabel("IS growth (2001\u20132007 mean = 100)")
    ax.set_xlabel("Year")
    apply_two_digit_year_ticks(ax)
    plt.show()

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
# def main():
if __name__ == "__main__":

    # 1. IS growth -----------------------------------------------------------
    state_area_table = load_state_adjusted_is_area()
    annual_is_growth_by_state = compute_annual_is_growth(state_area_table)

    # Drop DC to keep the 48 CONUS states analysed in the reference.
    annual_is_growth_by_state = annual_is_growth_by_state.drop(index="DC", errors="ignore")

    if (annual_is_growth_by_state <= 0).any().any():
        raise ValueError("Found non-positive IS growth; log outcome is undefined.")

    # 2. House-price exposure ------------------------------------------------
    annual_house_price_index = load_state_house_price_index()
    house_price_runup_exposure = compute_house_price_runup_exposure(
        annual_house_price_index, annual_is_growth_by_state.index
    )

    # 3. Panel + regressions -------------------------------------------------
    panel = build_log_growth_panel(annual_is_growth_by_state, house_price_runup_exposure)

    event_study = run_event_study(panel)

    main_did = run_main_did(panel)

    growth_by_tercile, tercile_counts = compute_is_growth_by_tercile(
        annual_is_growth_by_state, house_price_runup_exposure
    )

    # 4. Console summary -----------------------------------------------------
    main = main_did.iloc[0]
    print("=" * 72)
    print("Main DiD estimate (48 states, log IS growth, post = year >= 2008)")
    print(f"  coefficient  : {main['coefficient']:.4f}")
    print(f"  effect       : {main['effect_log_points']:.1f} log points"
          f"  (~ {main['effect_percent']:.1f}%)")
    print(f"  std. error   : {main['std_error']:.4f}   p = {main['p_value']:.4f}")
    print(f"  observations : {int(main['n_observations'])}"
          f"  ({int(main['n_states'])} states x {LAST_GROWTH_YEAR - FIRST_GROWTH_YEAR + 1} years)")
    print("=" * 72)
    print("Run-up tercile sizes:", tercile_counts.to_dict())

    # 5. Show figures (in memory only, not written to disk) ------------------
    plot_house_price_runup(event_study)
    plot_is_growth_grouped_by_states(growth_by_tercile, tercile_counts)


# if __name__ == "__main__":
#     main()
