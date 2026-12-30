"""
    State-level IS reduction-recovery bivariate scatterplot.

    Self-contained with the data shipped in this repository (no external
    project modules needed):

      results/isp_change_stats/state_level/state_is_area_change_adjust_cluster_1988_2020.csv

    The IS reduction and recovery rates after the 2008 financial crisis are
    computed from the raw annual IS areas in the CSV (percentage of the state
    total area):
        reduction = ((rate_2008_2011 - rate_2005_2008) / rate_2005_2008) * 100
        recovery  = (rate_2017_2020 / rate_2005_2008) * 100
    where each rate is the mean annual change of the IS percentage (or area)
    over three years.

    The bivariate scatterplot is shown with plt.show() and is not saved to disk.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from adjustText import adjust_text


# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

STATE_IS_CHANGE_CSV = (PROJECT_ROOT / 'results' / 'isp_change_stats' / 'state_level'
                       / 'state_is_area_change_adjust_cluster_1988_2020.csv')

# Thresholds shown in the figure
ARRAY_THRESHOLD_RECOVERY = np.array([45.0, 55.0])
ARRAY_THRESHOLD_REDUCTION = np.array([-60.0, -45.0])

# v4 colorbar: rows = recovery classes (low -> high),
#              columns = reduction classes (low -> high)
ARRAY_COLOR = np.array([['#e9e6f1', '#9ccae1', '#4fadcf'],
                        ['#e39bcb', '#9080be', '#3e64ad'],
                        ['#de50a6', '#833598', '#2b1a8a']])

REQUIRED_YEARS = (2005, 2008, 2011, 2017, 2020)


# ---------------------------------------------------------------------------
# Data loading and derived metrics
# ---------------------------------------------------------------------------
def load_state_annual_is_data(csv_filename=STATE_IS_CHANGE_CSV):
    """Load state-level annual IS areas from the long-format change statistics CSV.

    The CSV stores one row per state and adjacent year pair (year_1 -> year_2).
    This function pivots the table into one row per state with annual columns
    ``is_area_{year}`` (raw IS area), covering 1988-2020. Non-geometry state
    attributes (id, STUSPS, NAME, total_area) are kept alongside.
    """
    df_change = pd.read_csv(csv_filename, dtype={'STUSPS': str})

    required_columns = ['id', 'STUSPS', 'NAME', 'total_area',
                        'year_1', 'year_2', 'is_area_year_1', 'is_area_year_2']
    missing_columns = [col for col in required_columns if col not in df_change.columns]
    assert not missing_columns, f'Missing columns in {csv_filename}: {missing_columns}'
    assert len(df_change) > 0, f'No state records found in {csv_filename}'

    df_change = df_change.sort_values(['id', 'year_1']).reset_index(drop=True)

    list_records = []
    for _, df_state in df_change.groupby('STUSPS', sort=False):
        df_state = df_state.sort_values('year_1')
        array_year_1 = df_state['year_1'].to_numpy(dtype=int)
        array_year_2 = df_state['year_2'].to_numpy(dtype=int)

        assert np.all(array_year_2 == array_year_1 + 1), 'year_2 must equal year_1 + 1'
        assert np.all(array_year_1[1:] == array_year_2[:-1]), 'year pairs are not contiguous'

        array_year = np.concatenate([array_year_1, array_year_2[-1:]])
        array_is_area = np.concatenate([
            df_state['is_area_year_1'].to_numpy(dtype=float),
            df_state['is_area_year_2'].to_numpy(dtype=float)[-1:],
        ])

        record = {col: df_state[col].iloc[0] for col in ['id', 'STUSPS', 'NAME', 'total_area']}
        for year, value in zip(array_year, array_is_area):
            record[f'is_area_{year}'] = value
        list_records.append(record)

    df_annual_is = pd.DataFrame(list_records)
    assert df_annual_is['STUSPS'].is_unique, 'STUSPS is not unique'
    df_annual_is = df_annual_is.set_index('STUSPS', drop=False)

    print(f'Loaded {len(df_annual_is)} states with annual IS areas from: {csv_filename}')
    return df_annual_is


def calculate_fc_reduction_recovery_rates(df_annual_is):
    """Return IS reduction (%) and recovery (%) rates after the 2008 financial crisis.

    Rates are computed from the raw IS area percentage (IS area / total area):
        reduction = ((rate_2008_2011 - rate_2005_2008) / rate_2005_2008) * 100
        recovery  = (rate_2017_2020 / rate_2005_2008) * 100
    where each rate is the mean annual change of IS percentage over three years.
    """
    for year in REQUIRED_YEARS:
        column = f'is_area_{year}'
        assert column in df_annual_is.columns, f'{column} not found in IS area data'

    array_total_area = df_annual_is['total_area'].to_numpy(dtype=float)

    def get_is_pct(year):
        return df_annual_is[f'is_area_{year}'].to_numpy(dtype=float) / array_total_area * 100.0

    is_increase_rate_2005_2008 = (get_is_pct(2008) - get_is_pct(2005)) / 3.0
    is_increase_rate_2008_2011 = (get_is_pct(2011) - get_is_pct(2008)) / 3.0
    is_increase_rate_2017_2020 = (get_is_pct(2020) - get_is_pct(2017)) / 3.0

    with np.errstate(divide='ignore', invalid='ignore'):
        array_reduction_rate = ((is_increase_rate_2008_2011 - is_increase_rate_2005_2008)
                                / is_increase_rate_2005_2008 * 100.0)
        array_recovery_rate = (is_increase_rate_2017_2020
                               / is_increase_rate_2005_2008 * 100.0)

    return array_reduction_rate, array_recovery_rate


def get_overall_reduction_recovery_stats(df_annual_is):
    """Return the overall (summed across all states) reduction and recovery percentages.

    This represents the condition of all analyzed states as a whole, rather than
    averaging the reduction/recovery of each individual state.
    """
    for year in REQUIRED_YEARS:
        assert f'is_area_{year}' in df_annual_is.columns, f'is_area_{year} not found'

    is_area_2005 = df_annual_is['is_area_2005'].sum()
    is_area_2008 = df_annual_is['is_area_2008'].sum()
    is_area_2011 = df_annual_is['is_area_2011'].sum()
    is_area_2017 = df_annual_is['is_area_2017'].sum()
    is_area_2020 = df_annual_is['is_area_2020'].sum()

    is_increase_rate_2005_2008 = (is_area_2008 - is_area_2005) / 3.0
    is_increase_rate_2008_2011 = (is_area_2011 - is_area_2008) / 3.0
    is_reduction_rate = ((is_increase_rate_2008_2011 - is_increase_rate_2005_2008)
                         / is_increase_rate_2005_2008 * 100.0)

    is_increase_rate_2017_2020 = (is_area_2020 - is_area_2017) / 3.0
    is_recovery_rate = (is_increase_rate_2017_2020 / is_increase_rate_2005_2008 * 100.0)

    return is_reduction_rate, is_recovery_rate


# ---------------------------------------------------------------------------
# Bivariate plot helpers
# ---------------------------------------------------------------------------
def separate_points_into_regions(array_reduction_rate, array_recovery_rate,
                                 array_threshold_reduction, array_threshold_recovery,
                                 array_color):
    """Separate the points into 9 regions based on the reduction/recovery thresholds."""
    rows = []

    for i_color in range(0, np.shape(array_color)[0]):
        for j_color in range(0, np.shape(array_color)[1]):

            if i_color == 0:
                mask_recovery = (array_recovery_rate <= array_threshold_recovery[i_color])
            elif i_color == np.shape(array_color)[0] - 1:
                mask_recovery = (array_recovery_rate > array_threshold_recovery[i_color - 1])
            else:
                mask_recovery = ((array_recovery_rate > array_threshold_recovery[i_color - 1])
                                 & (array_recovery_rate <= array_threshold_recovery[i_color]))

            if j_color == 0:
                mask_reduction = (array_reduction_rate <= array_threshold_reduction[j_color])
            elif j_color == np.shape(array_color)[1] - 1:
                mask_reduction = (array_reduction_rate > array_threshold_reduction[j_color - 1])
            else:
                mask_reduction = ((array_reduction_rate > array_threshold_reduction[j_color - 1])
                                  & (array_reduction_rate <= array_threshold_reduction[j_color]))

            mask_region = mask_reduction & mask_recovery

            x_plot = array_reduction_rate[mask_region]
            y_plot = array_recovery_rate[mask_region]

            for xi, yi in zip(x_plot, y_plot):
                rows.append({'x': xi, 'y': yi, 'region': f'region_{i_color}_{j_color}'})

    return pd.DataFrame(rows, columns=['x', 'y', 'region'])


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_bivariate_scatterplot(df_annual_is,
                               array_reduction_rate, array_recovery_rate,
                               array_threshold_recovery=ARRAY_THRESHOLD_RECOVERY,
                               array_threshold_reduction=ARRAY_THRESHOLD_REDUCTION,
                               array_color=ARRAY_COLOR,
                               xlim=(-85, 0), ylim=(10, 100),
                               flag_annotation_name=True,
                               figsize=(14, 14)):
    """Plot the state-level bivariate scatterplot of IS reduction vs. recovery rate.

    All states are colored by the 9 reduction-recovery regions. The figure is
    shown with plt.show() and is not saved to disk.
    """
    df_point_region = separate_points_into_regions(
        array_reduction_rate, array_recovery_rate,
        array_threshold_reduction=array_threshold_reduction,
        array_threshold_recovery=array_threshold_recovery,
        array_color=array_color,
    )

    x_label = 'Reduction percentage (%)'
    y_label = 'Recovery percentage (%)'

    sns.set_style("white")
    matplotlib.rcParams['font.family'] = "Arial"

    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=figsize)
    tick_label_size = 34
    axis_label_size = 38
    tick_length = 8
    fontsize_annotation = 22

    for spine in ax.spines.values():
        spine.set_linewidth(3.0)

    # plot the hlines and vlines
    for threshold_recovery in array_threshold_recovery:
        ax.hlines(y=threshold_recovery, xmin=xlim[0], xmax=xlim[1],
                  colors='#929591', linestyles='dashed', linewidth=2.5)
    for threshold_reduction in array_threshold_reduction:
        ax.vlines(x=threshold_reduction, ymin=ylim[0], ymax=ylim[1],
                  colors='#929591', linestyles='dashed', linewidth=2.5)

    # plot the states colored by region
    for i_color in range(0, np.shape(array_color)[0]):
        for j_color in range(0, np.shape(array_color)[1]):
            mask_region = df_point_region['region'] == f'region_{i_color}_{j_color}'
            x_plot = df_point_region.loc[mask_region, 'x'].values
            y_plot = df_point_region.loc[mask_region, 'y'].values
            ax.scatter(x_plot, y_plot, s=150, c=array_color[i_color, j_color],
                       edgecolors='black', linewidths=1.2)

    if flag_annotation_name:
        list_annotation_name = df_annual_is['STUSPS'].values
        assert list_annotation_name is not None, 'Please provide the list of annotation names!'

        texts = []
        for i in range(len(list_annotation_name)):
            texts.append(ax.text(array_reduction_rate[i],
                                 array_recovery_rate[i],
                                 list_annotation_name[i],
                                 fontsize=fontsize_annotation,
                                 ha='center'))

        # Automatically adjust to prevent overlap
        adjust_text(texts, only_move={'texts': 'xy'},
                    arrowprops=None)

    ax.tick_params('x', labelsize=tick_label_size, direction='out', length=tick_length,
                   bottom=True, width=2.5)
    ax.tick_params('y', labelsize=tick_label_size, direction='out', length=tick_length,
                   left=True, width=2.5)

    ax.set_xlabel(x_label, size=axis_label_size)
    ax.set_ylabel(y_label, size=axis_label_size)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    df_annual_is = load_state_annual_is_data(csv_filename=STATE_IS_CHANGE_CSV)

    array_reduction_rate, array_recovery_rate = calculate_fc_reduction_recovery_rates(df_annual_is)

    print(f'Mean IS reduction rate: {np.nanmean(array_reduction_rate):.4f} %')
    print(f'Mean IS recovery rate: {np.nanmean(array_recovery_rate):.4f} %')

    # overall reduction and recovery rate
    (is_reduction_rate, is_recovery_rate) = get_overall_reduction_recovery_stats(df_annual_is)
    print(f'Total IS reduction percentage: {is_reduction_rate:.4f} %')
    print(f'Total IS recovery percentage: {is_recovery_rate:.4f} %')

    plot_bivariate_scatterplot(
        df_annual_is=df_annual_is,
        array_reduction_rate=array_reduction_rate,
        array_recovery_rate=array_recovery_rate,
        array_threshold_recovery=ARRAY_THRESHOLD_RECOVERY,
        array_threshold_reduction=ARRAY_THRESHOLD_REDUCTION,
        flag_annotation_name=True,
    )


if __name__ == '__main__':
    main()
