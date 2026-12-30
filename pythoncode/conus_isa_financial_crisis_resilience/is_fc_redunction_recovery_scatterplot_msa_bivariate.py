"""
    MSA-level IS reduction-recovery bivariate scatterplot and typical-typology extraction.

    This script merges the former msa_is_change_typical_typology_extract.py into
    is_fc_redunction_recovery_scatterplot_msa_bivariate.py and is self-contained
    with the data shipped in this repository (no external project modules needed):

      results/isp_change_stats/msa_level/msa_m1_is_area_change_adjust_cluster_1988_2020.csv
      data/socio_economic/MSA_level/MSA_population.csv

    Outputs:
      results/isp_change_stats/msa_level/msa_m1_is_area_change_adjust_cluster_1988_2020_typology.xlsx

    The bivariate scatterplot is displayed with plt.show() (not saved to disk).

    The top 10 population MSAs and the top 3 typical MSAs of each of the four
    IS-change typologies (Stagnant, Waning, Robust, Rebounding) are highlighted
    in the plot.

    IS impact and recovery after the 2008 financial crisis:
      Impact (reduction): IS increase rate 2005-2008 vs. 2008-2011
      Recovery: IS increase rate 2017-2020 / IS increase rate 2005-2008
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

MSA_IS_CHANGE_CSV = (PROJECT_ROOT / 'results' / 'isp_change_stats' / 'msa_level'
                     / 'msa_m1_is_area_change_adjust_cluster_1988_2020.csv')
MSA_POPULATION_CSV = (PROJECT_ROOT / 'data' / 'socio_economic' / 'MSA_level'
                      / 'MSA_population.csv')

OUTPUT_TYPOLOGY_XLSX = (PROJECT_ROOT / 'results' / 'isp_change_stats' / 'msa_level'
                        / 'msa_m1_is_area_change_adjust_cluster_1988_2020_typology.xlsx')

PRE_CRISIS_GROWTH_COLUMN = 'Pre-crisis growth (km² yr−1)'

PRE_CRISIS_START_YEAR = 2005
PRE_CRISIS_END_YEAR = 2008

# Thresholds shown in the typology figure (synchronized with the state-level plot).
ARRAY_THRESHOLD_RECOVERY = np.array([45.0, 55.0])
ARRAY_THRESHOLD_REDUCTION = np.array([-60.0, -45.0])

TOP_N_TYPOLOGY = 10
MIN_PRE_CRISIS_GROWTH = 1.0
PRE_CRISIS_YEARS = (2005, 2008, 2011, 2017, 2020)
PRE_CRISIS_YEAR_1 = 2001
PRE_CRISIS_YEAR_END = 2020

# v4 colorbar: rows = recovery classes (low -> high), columns = reduction classes (low -> high)
ARRAY_COLOR = np.array([['#e9e6f1', '#9ccae1', '#4fadcf'],
                        ['#e39bcb', '#9080be', '#3e64ad'],
                        ['#de50a6', '#833598', '#2b1a8a']])

# Typology names and whether the larger score means more typical.
TYPOLOGY_ORDER = [('Stagnant', False), ('Waning', False),
                  ('Robust', True), ('Rebounding', True)]


# ---------------------------------------------------------------------------
# Data loading and derived metrics
# ---------------------------------------------------------------------------
def load_msa_annual_is_data(csv_filename=MSA_IS_CHANGE_CSV,
                            flag_mask_micropolitan=True):
    """Load MSA-level annual IS areas from the long-format change statistics CSV.

    The CSV stores one row per MSA and adjacent year pair (year_1 -> year_2) with
    raw and regression-adjusted IS areas for both years. This function pivots the
    table into one row per MSA with annual columns ``is_area_{year}`` (raw) and
    ``is_area_adjust_{year}`` (adjusted), covering 1988-2020.

    The original MSA ``id`` is kept as the DataFrame index so that the typology
    workbook can trace every selected MSA back to the source CSV.
    """
    df_change = pd.read_csv(csv_filename, dtype={'CBSAFP': str, 'GEOID': str})

    required_columns = ['CBSAFP', 'AFFGEOID', 'GEOID', 'NAME', 'LSAD', 'id',
                        'total_area', 'year_1', 'year_2',
                        'is_area_year_1', 'is_area_year_2',
                        'is_area_year_1_adjust', 'is_area_year_2_adjust']
    missing_columns = [col for col in required_columns if col not in df_change.columns]
    assert not missing_columns, f'Missing columns in {csv_filename}: {missing_columns}'

    if flag_mask_micropolitan:
        # keep the Metropolitan Statistical Areas (LSAD == 'M1') only
        df_change = df_change[df_change['LSAD'] == 'M1'].copy()
    assert len(df_change) > 0, f'No MSA records found in {csv_filename}'

    df_change = df_change.sort_values(['id', 'year_1']).reset_index(drop=True)

    list_records = []
    for _, df_msa in df_change.groupby('GEOID', sort=False):
        df_msa = df_msa.sort_values('year_1')
        array_year_1 = df_msa['year_1'].to_numpy(dtype=int)
        array_year_2 = df_msa['year_2'].to_numpy(dtype=int)

        assert np.all(array_year_2 == array_year_1 + 1), 'year_2 must equal year_1 + 1'
        assert np.all(array_year_1[1:] == array_year_2[:-1]), 'year pairs are not contiguous'

        array_year = np.concatenate([array_year_1, array_year_2[-1:]])
        array_is_area = np.concatenate([
            df_msa['is_area_year_1'].to_numpy(dtype=float),
            df_msa['is_area_year_2'].to_numpy(dtype=float)[-1:],
        ])
        array_is_area_adjust = np.concatenate([
            df_msa['is_area_year_1_adjust'].to_numpy(dtype=float),
            df_msa['is_area_year_2_adjust'].to_numpy(dtype=float)[-1:],
        ])

        record = {col: df_msa[col].iloc[0] for col in
                  ['CBSAFP', 'AFFGEOID', 'GEOID', 'NAME', 'LSAD', 'id', 'total_area']}
        for year, value in zip(array_year, array_is_area):
            record[f'is_area_{year}'] = value
        for year, value in zip(array_year, array_is_area_adjust):
            record[f'is_area_adjust_{year}'] = value
        list_records.append(record)

    df_annual_is = pd.DataFrame(list_records)
    assert df_annual_is['id'].is_unique, 'MSA id is not unique'
    df_annual_is = df_annual_is.set_index('id', drop=False)

    print(f'Loaded {len(df_annual_is)} M1 MSAs with annual IS areas from: {csv_filename}')
    return df_annual_is


def calculate_fc_reduction_recovery_rates(df_annual_is):
    """Return IS reduction (%) and recovery (%) rates after the 2008 financial crisis.

    Rates are computed from the raw IS area percentage (IS area / total area), as in
    the original fc-impact calculation:
        reduction = ((rate_2008_2011 - rate_2005_2008) / rate_2005_2008) * 100
        recovery  = (rate_2017_2020 / rate_2005_2008) * 100
    where each rate is the mean annual change of IS percentage over three years.
    """
    array_total_area = df_annual_is['total_area'].to_numpy(dtype=float)

    def get_is_pct(year):
        column = f'is_area_{year}'
        assert column in df_annual_is.columns, f'{column} not found in IS area data'
        return df_annual_is[column].to_numpy(dtype=float) / array_total_area * 100.0

    is_increase_rate_2005_2008 = (get_is_pct(2008) - get_is_pct(2005)) / 3.0
    is_increase_rate_2008_2011 = (get_is_pct(2011) - get_is_pct(2008)) / 3.0
    is_increase_rate_2017_2020 = (get_is_pct(2020) - get_is_pct(2017)) / 3.0

    with np.errstate(divide='ignore', invalid='ignore'):
        array_reduction_rate = ((is_increase_rate_2008_2011 - is_increase_rate_2005_2008)
                                / is_increase_rate_2005_2008 * 100.0)
        array_recovery_rate = (is_increase_rate_2017_2020
                               / is_increase_rate_2005_2008 * 100.0)

    return array_reduction_rate, array_recovery_rate


def calculate_pre_crisis_growth(df_annual_is, start_year=2005, end_year=2008):
    """Calculate area-adjusted mean annual IS growth in km2/year (default 2005-2008).

    Uses the regression-adjusted IS area columns already provided in the
    change-statistics CSV (``is_area_adjust_{year}``), which correspond to the
    adjustment previously performed by cal_isp_reg_confidence_interval().
    """
    if end_year <= start_year:
        raise ValueError('end_year must be later than start_year')

    column_start = f'is_area_adjust_{start_year}'
    column_end = f'is_area_adjust_{end_year}'
    assert column_start in df_annual_is.columns, f'{column_start} not found in IS area data'
    assert column_end in df_annual_is.columns, f'{column_end} not found in IS area data'

    array_is_area_start_adjust = df_annual_is[column_start].to_numpy(dtype=float)
    array_is_area_end_adjust = df_annual_is[column_end].to_numpy(dtype=float)

    return ((array_is_area_end_adjust - array_is_area_start_adjust)
            / (end_year - start_year) / 1e6)


def get_overall_reduction_recovery_stats(df_annual_is):
    """Return the overall (summed across all MSAs) reduction and recovery percentages.

    This represents the condition of all analyzed MSAs as a whole, rather than
    averaging the reduction/recovery of each individual MSA.
    """
    for year in PRE_CRISIS_YEARS:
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
    is_recovery_rate = is_increase_rate_2017_2020 / is_increase_rate_2005_2008 * 100.0

    return is_reduction_rate, is_recovery_rate


# ---------------------------------------------------------------------------
# Population data
# ---------------------------------------------------------------------------
def read_msa_population(filename=MSA_POPULATION_CSV):
    """Read the BEA MSA population table (CAINC1, wide format: GeoFips + years)."""
    df_msa_pop = pd.read_csv(filename, encoding='latin1', skiprows=5)
    assert 'GeoFips' in df_msa_pop.columns, f'Unexpected population table layout: {filename}'
    df_msa_pop['GeoFips'] = (df_msa_pop['GeoFips'].astype(str)
                             .str.strip().str.strip('"'))
    return df_msa_pop


def extract_msa_population(df_msa, df_msa_pop, array_target_year=None):
    """Extract annual MSA population (thousands) for the requested years.

    MSAs are matched to the BEA table by CBSAFP == GeoFips. MSAs without a
    matching FIPS code (e.g. renamed/delineated CBSAs) receive NaN.
    """
    if array_target_year is None:
        array_target_year = np.arange(2001, 2021)
    array_target_year = np.asarray(array_target_year)

    df_pop_indexed = df_msa_pop.drop_duplicates(subset='GeoFips').set_index('GeoFips')
    array_pop = np.full((len(df_msa), len(array_target_year)), np.nan)

    for i_obj in range(len(df_msa)):
        geofips = f"{df_msa['CBSAFP'].values[i_obj]}"

        if geofips not in df_pop_indexed.index:
            continue

        row_pop = df_pop_indexed.loc[geofips]
        for j_year, year in enumerate(array_target_year):
            column = str(int(year))
            if column not in row_pop.index:
                continue
            value = row_pop[column]
            if pd.isna(value) or str(value).strip() == '(NA)':
                continue
            array_pop[i_obj, j_year] = float(value)

    array_pop = array_pop / 1000.0  # convert the population to thousands

    return array_target_year, array_pop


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
# Typology extraction
# ---------------------------------------------------------------------------
def get_typology_scores(array_reduction_rate, array_recovery_rate,
                        array_threshold_recovery=ARRAY_THRESHOLD_RECOVERY,
                        array_threshold_reduction=ARRAY_THRESHOLD_REDUCTION):
    """Return the ranking score arrays for the four IS-change typologies."""
    array_rank_type1 = array_recovery_rate + array_reduction_rate
    array_rank_type2 = array_recovery_rate - array_reduction_rate

    # Robust (upper right): the larger the rank, the more typical.
    array_robust = array_rank_type1.copy()
    array_robust[~((array_recovery_rate > array_threshold_recovery[1])
                   & (array_reduction_rate > array_threshold_reduction[1]))] = np.nan

    # Stagnant (lower left): the lower the rank, the more typical.
    array_stagnant = array_rank_type1.copy()
    array_stagnant[~((array_recovery_rate < array_threshold_recovery[0])
                     & (array_reduction_rate < array_threshold_reduction[0]))] = np.nan

    # Rebounding (upper left): the larger the rank, the more typical.
    array_rebounding = array_rank_type2.copy()
    array_rebounding[~((array_recovery_rate > array_threshold_recovery[1])
                       & (array_reduction_rate < array_threshold_reduction[0]))] = np.nan

    # Waning (lower right): the lower the rank, the more typical.
    array_waning = array_rank_type2.copy()
    array_waning[~((array_recovery_rate < array_threshold_recovery[0])
                   & (array_reduction_rate > array_threshold_reduction[1]))] = np.nan

    return {
        'Robust': array_robust,
        'Stagnant': array_stagnant,
        'Rebounding': array_rebounding,
        'Waning': array_waning,
    }


def get_top_typology_dataframe(df_annual_is, array_score,
                               array_reduction_rate, array_recovery_rate,
                               array_pre_crisis_growth, top_n=10,
                               descending=False, min_pre_crisis_growth=None):
    """Return the top N MSAs, optionally filtering by pre-crisis growth."""
    if top_n < 1:
        raise ValueError('top_n must be a positive integer')

    index_valid = np.flatnonzero(np.isfinite(array_score))
    if min_pre_crisis_growth is not None:
        index_valid = index_valid[
            array_pre_crisis_growth[index_valid] >= min_pre_crisis_growth
        ]

    index_sort = index_valid[np.argsort(array_score[index_valid])]
    if descending:
        index_sort = index_sort[::-1]
    index_top_n = index_sort[:top_n]

    return pd.DataFrame({
        'MSA_index': df_annual_is.index.values[index_top_n],
        'MSA_index_iloc': index_top_n,
        'Rank': np.arange(1, len(index_top_n) + 1),
        'MSA': df_annual_is['NAME'].values[index_top_n],
        'Reduction (%)': array_reduction_rate[index_top_n],
        'Recovery (%)': array_recovery_rate[index_top_n],
        PRE_CRISIS_GROWTH_COLUMN: array_pre_crisis_growth[index_top_n],
    })


def build_typology_rankings(df_annual_is, array_reduction_rate, array_recovery_rate,
                            array_pre_crisis_growth, typology_scores,
                            top_n=TOP_N_TYPOLOGY, min_pre_crisis_growth=None):
    """Build the top-N ranking dataframes for the four typologies."""
    ranking_inputs = {
        'df_annual_is': df_annual_is,
        'array_reduction_rate': array_reduction_rate,
        'array_recovery_rate': array_recovery_rate,
        'array_pre_crisis_growth': array_pre_crisis_growth,
    }

    typology_dataframes = {}
    for typology_name, descending in TYPOLOGY_ORDER:
        typology_dataframes[typology_name] = get_top_typology_dataframe(
            array_score=typology_scores[typology_name],
            top_n=top_n,
            descending=descending,
            min_pre_crisis_growth=min_pre_crisis_growth,
            **ranking_inputs,
        )
    return typology_dataframes


def save_typology_rankings(output_xlsx, typology_original, typology_growth,
                           min_pre_crisis_growth=MIN_PRE_CRISIS_GROWTH):
    """Save both ranking sets to a single xlsx workbook, one sheet per typology."""
    ranking_original_name = 'Original ranking'
    ranking_growth_name = (f'Ranking with pre-crisis growth >= '
                           f'{min_pre_crisis_growth:g} km² yr−1')

    Path(output_xlsx).parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_xlsx, engine='openpyxl') as writer:
        for typology_name in typology_original.keys():
            df_typology_top_n = typology_original[typology_name]
            df_growth_top_n = typology_growth[typology_name]

            # Original ranking
            pd.DataFrame([[ranking_original_name]]).to_excel(
                writer, sheet_name=typology_name, startrow=0,
                index=False, header=False)
            df_typology_top_n.to_excel(
                writer, sheet_name=typology_name, startrow=1, index=False)

            # Ranking with pre-crisis growth >= 1 km² yr−1
            start_row_growth = len(df_typology_top_n) + 3
            pd.DataFrame([[ranking_growth_name]]).to_excel(
                writer, sheet_name=typology_name, startrow=start_row_growth,
                index=False, header=False)
            df_growth_top_n.to_excel(
                writer, sheet_name=typology_name, startrow=start_row_growth + 1,
                index=False)

    print(f'\nSaved typology rankings to: {output_xlsx}')


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_bivariate_scatterplot(df_annual_is,
                               array_reduction_rate, array_recovery_rate,
                               array_pop, array_pre_crisis_growth,
                               typology_scores,
                               array_threshold_recovery=ARRAY_THRESHOLD_RECOVERY,
                               array_threshold_reduction=ARRAY_THRESHOLD_REDUCTION,
                               flag_plot_all_points=False,
                               flag_annotation_name=False):
    """Plot the bivariate scatterplot of IS reduction rate vs recovery rate.

    The top 10 population MSAs and the top 3 typical MSAs of each typology
    (pre-crisis growth >= 1 km2/year) are highlighted. The figure is shown
    with plt.show() and is not saved to disk.
    """
    df_point_region = separate_points_into_regions(
        array_reduction_rate, array_recovery_rate,
        array_threshold_reduction=array_threshold_reduction,
        array_threshold_recovery=array_threshold_recovery,
        array_color=ARRAY_COLOR,
    )

    xlim = (-100, 80)
    ylim = (-25, 120)

    x_label = 'Reduction percentage (%)'
    y_label = 'Recovery percentage (%)'
    figsize = (14, 14)

    sns.set_style("white")
    matplotlib.rcParams['font.family'] = "Arial"

    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=figsize)
    tick_label_size = 34
    axis_label_size = 38
    tick_length = 8

    for spine in ax.spines.values():
        spine.set_linewidth(3.0)

    # Draw all MSAs colored by the 9 reduction-recovery regions. Kept disabled by
    # default to preserve the original figure (only highlighted MSAs are shown);
    # set flag_plot_all_points=True to display the full bivariate scatter.
    if flag_plot_all_points:
        for i_color in range(0, np.shape(ARRAY_COLOR)[0]):
            for j_color in range(0, np.shape(ARRAY_COLOR)[1]):
                mask_region = df_point_region['region'] == f'region_{i_color}_{j_color}'
                x_plot = df_point_region.loc[mask_region, 'x'].values
                y_plot = df_point_region.loc[mask_region, 'y'].values
                ax.scatter(x_plot, y_plot, s=120, c=ARRAY_COLOR[i_color, j_color],
                           edgecolors='black', linewidths=1.2)

    # plot the hlines and vlines
    for threshold_recovery in array_threshold_recovery:
        ax.hlines(y=threshold_recovery, xmin=xlim[0], xmax=xlim[1],
                  colors='#929591', linestyles='dashed', linewidth=2.5)
    for threshold_reduction in array_threshold_reduction:
        ax.vlines(x=threshold_reduction, ymin=ylim[0], ymax=ylim[1],
                  colors='#929591', linestyles='dashed', linewidth=2.5)

    # plot for the top 10 population MSAs
    list_annotation_name = df_annual_is['NAME'].values
    array_pop_2020 = np.nan_to_num(array_pop[:, -1], nan=0.0)
    index_sort_population = np.argsort(array_pop_2020)[::-1]

    for i_index_sort in range(1, 11):
        index = index_sort_population[i_index_sort - 1]

        reduction_rate_value = array_reduction_rate[index]
        recovery_rate_value = array_recovery_rate[index]

        mask_region = ((df_point_region['x'] == reduction_rate_value)
                       & (df_point_region['y'] == recovery_rate_value))
        assert np.sum(mask_region) == 1, 'The point for annotation is not unique!'

        color_plot = df_point_region['region'].values[mask_region][0]
        (i_color, j_color) = color_plot.split('_')[1:3]
        i_color = int(i_color)
        j_color = int(j_color)

        ax.scatter(reduction_rate_value, recovery_rate_value, s=150,
                   c=ARRAY_COLOR[i_color, j_color], edgecolors='black', linewidths=1.2)

    # highlight the top 3 MSAs for each typology using the same selection as the
    # typology workbook (pre-crisis growth >= 1 km2/year)
    texts = []

    for typology_name, descending in TYPOLOGY_ORDER:
        df_top3 = get_top_typology_dataframe(
            df_annual_is=df_annual_is,
            array_score=typology_scores[typology_name],
            array_reduction_rate=array_reduction_rate,
            array_recovery_rate=array_recovery_rate,
            array_pre_crisis_growth=array_pre_crisis_growth,
            top_n=3,
            descending=descending,
            min_pre_crisis_growth=MIN_PRE_CRISIS_GROWTH,
        )

        print(f'\n{typology_name} (top 3, pre-crisis growth >= {MIN_PRE_CRISIS_GROWTH:g} km² yr−1):')
        for _, row in df_top3.iterrows():
            reduction_rate_value = row['Reduction (%)']
            recovery_rate_value = row['Recovery (%)']
            annotation_name = row['MSA']
            print(f"  Rank {int(row['Rank'])}: {annotation_name}")

            if flag_annotation_name:
                texts.append(ax.text(reduction_rate_value,
                                     recovery_rate_value,
                                     annotation_name,
                                     fontsize=22,
                                     ha='center'))

            mask_region = ((df_point_region['x'] == reduction_rate_value)
                           & (df_point_region['y'] == recovery_rate_value))
            assert np.sum(mask_region) == 1, 'The point for annotation is not unique!'

            color_plot = df_point_region['region'].values[mask_region][0]
            (i_color, j_color) = color_plot.split('_')[1:3]
            i_color = int(i_color)
            j_color = int(j_color)

            ax.scatter(reduction_rate_value, recovery_rate_value, s=150,
                       c=ARRAY_COLOR[i_color, j_color], edgecolors='black', linewidths=1.2)

    if flag_annotation_name:
        assert list_annotation_name is not None, 'Please provide the list of annotation names!'

        # Automatically adjust to prevent overlap
        adjust_text(texts, only_move={'texts': 'xy'},
                    arrowprops=None)

    ax.tick_params('x', labelsize=tick_label_size, direction='out', length=tick_length, bottom=True, width=2.0)
    ax.tick_params('y', labelsize=tick_label_size, direction='out', length=tick_length, left=True, width=2.0)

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

    # ------------------------------------------------------------------
    # 1. Load the MSA-level IS area change data (self-contained CSV)
    # ------------------------------------------------------------------
    df_annual_is = load_msa_annual_is_data(csv_filename=MSA_IS_CHANGE_CSV,
                                           flag_mask_micropolitan=True)

    array_reduction_rate, array_recovery_rate = calculate_fc_reduction_recovery_rates(df_annual_is)
    df_annual_is['is_reduction_rate_fc'] = array_reduction_rate
    df_annual_is['is_recovery_rate_fc'] = array_recovery_rate

    print(f'Mean IS reduction rate: {np.nanmean(array_reduction_rate):.4f} %')
    print(f'Mean IS recovery rate: {np.nanmean(array_recovery_rate):.4f} %')

    # overall reduction and recovery rate
    (is_reduction_rate, is_recovery_rate) = get_overall_reduction_recovery_stats(df_annual_is)
    print(f'Total IS reduction percentage: {is_reduction_rate:.4f} %')
    print(f'Total IS recovery percentage: {is_recovery_rate:.4f} %')

    # area-adjusted pre-crisis growth over 2005-2008, in km2/year
    array_pre_crisis_growth = calculate_pre_crisis_growth(
        df_annual_is=df_annual_is,
        start_year=PRE_CRISIS_START_YEAR,
        end_year=PRE_CRISIS_END_YEAR,
    )
    df_annual_is[PRE_CRISIS_GROWTH_COLUMN] = array_pre_crisis_growth

    # ------------------------------------------------------------------
    # 2. Extract the typical MSAs for the four IS-change typologies
    # ------------------------------------------------------------------
    typology_scores = get_typology_scores(
        array_reduction_rate=array_reduction_rate,
        array_recovery_rate=array_recovery_rate,
        array_threshold_recovery=ARRAY_THRESHOLD_RECOVERY,
        array_threshold_reduction=ARRAY_THRESHOLD_REDUCTION,
    )

    typology_top10_dataframes = build_typology_rankings(
        df_annual_is=df_annual_is,
        array_reduction_rate=array_reduction_rate,
        array_recovery_rate=array_recovery_rate,
        array_pre_crisis_growth=array_pre_crisis_growth,
        typology_scores=typology_scores,
        top_n=TOP_N_TYPOLOGY,
    )

    # Generate a second, independent ranking after excluding MSAs whose
    # area-adjusted pre-crisis growth is below 1 km2/year. The Top N is
    # selected again from all eligible MSAs, not merely from the lists above.
    typology_top10_dataframes_growth_ge_1 = build_typology_rankings(
        df_annual_is=df_annual_is,
        array_reduction_rate=array_reduction_rate,
        array_recovery_rate=array_recovery_rate,
        array_pre_crisis_growth=array_pre_crisis_growth,
        typology_scores=typology_scores,
        top_n=TOP_N_TYPOLOGY,
        min_pre_crisis_growth=MIN_PRE_CRISIS_GROWTH,
    )

    ranking_original_name = 'Original ranking'
    ranking_growth_name = (f'Ranking with pre-crisis growth >= '
                           f'{MIN_PRE_CRISIS_GROWTH:g} km² yr−1')
    ranking_sets = {
        ranking_original_name: typology_top10_dataframes,
        ranking_growth_name: typology_top10_dataframes_growth_ge_1,
    }
    for ranking_name, typology_dataframes in ranking_sets.items():
        for typology_name, df_typology_top_n in typology_dataframes.items():
            print(f'\n{ranking_name} - {typology_name}')
            print(df_typology_top_n.to_string(index=False,
                                              float_format=lambda value: f'{value:.3f}'))

    save_typology_rankings(output_xlsx=OUTPUT_TYPOLOGY_XLSX,
                           typology_original=typology_top10_dataframes,
                           typology_growth=typology_top10_dataframes_growth_ge_1,
                           min_pre_crisis_growth=MIN_PRE_CRISIS_GROWTH)

    # ------------------------------------------------------------------
    # 3. Bivariate scatterplot of reduction rate vs recovery rate
    # ------------------------------------------------------------------
    df_msa_pop = read_msa_population(filename=MSA_POPULATION_CSV)
    array_target_year = np.arange(PRE_CRISIS_YEAR_1, PRE_CRISIS_YEAR_END + 1)

    (_, array_pop) = extract_msa_population(df_annual_is,
                                            df_msa_pop,
                                            array_target_year=array_target_year)

    plot_bivariate_scatterplot(
        df_annual_is=df_annual_is,
        array_reduction_rate=array_reduction_rate,
        array_recovery_rate=array_recovery_rate,
        array_pop=array_pop,
        array_pre_crisis_growth=array_pre_crisis_growth,
        typology_scores=typology_scores,
        array_threshold_recovery=ARRAY_THRESHOLD_RECOVERY,
        array_threshold_reduction=ARRAY_THRESHOLD_REDUCTION,
        flag_plot_all_points=False,
        flag_annotation_name=False,
    )


if __name__ == '__main__':
    main()
