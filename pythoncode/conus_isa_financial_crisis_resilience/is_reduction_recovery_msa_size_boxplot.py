"""
    Relationship between MSA size and the IS reduction / recovery percentage
    during the 2008 financial crisis (boxplots + statistical tests).

    This script merges the former
      is_fc_reduction_recovery_msa_size_boxplot.py
      is_redunction_recovery_msa_size.py
    into one self-contained script that only needs the data shipped in this
    repository (no external project modules, no geopackage input):

      results/isp_change_stats/msa_level/msa_m1_is_area_change_adjust_cluster_1988_2020.csv
      data/socio_economic/MSA_level/MSA_population.csv

    IS reduction / recovery rates (per MSA, from the annual IS area series):
        reduction = ((rate_2008_2011 - rate_2005_2008) / rate_2005_2008) * 100
        recovery  = rate_2017_2020 / rate_2005_2008 * 100
    where rate_2005_2008 (rate_2008_2011, rate_2017_2020) is the mean annual
    change of the IS percentage (IS area / MSA total area * 100) over the
    corresponding three-year window:
        2005-2008: pre-crisis growth
        2008-2011: post-crisis growth (impact / reduction)
        2017-2020: recovery

    The MSA size is based on the population in 2020, which can also be
    determined by the GDP size (results are similar, but population is more
    widely used to define the MSA size). MSA size is divided into 4 categories:
        1: < 250 thousands
        2: 250 - 500 thousands
        3: 500 thousands - 1 million
        4: > 1 million

    The boxplots are displayed with plt.show() (no image file is written).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import statsmodels.formula.api as smf


# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MSA_IS_CHANGE_CSV = (PROJECT_ROOT / 'results' / 'isp_change_stats' / 'msa_level'
                     / 'msa_m1_is_area_change_adjust_cluster_1988_2020.csv')
MSA_POPULATION_CSV = (PROJECT_ROOT / 'data' / 'socio_economic' / 'MSA_level'
                      / 'MSA_population.csv')

# Years defining the pre-crisis, impact (reduction) and recovery windows
PRE_CRISIS_START_YEAR = 2005
PRE_CRISIS_END_YEAR = 2008
IMPACT_END_YEAR = 2011
RECOVERY_END_YEAR = 2020

POPULATION_YEAR = 2020
POPULATION_CATEGORY_LABELS = {1: '< 250k', 2: '250k-500k', 3: '500k-1M', 4: '> 1M'}


# ---------------------------------------------------------------------------
# Data loading and derived metrics
# ---------------------------------------------------------------------------
def load_msa_annual_is_data(csv_filename=MSA_IS_CHANGE_CSV,
                            flag_mask_micropolitan=True):
    """Load MSA-level annual IS areas from the long-format change statistics CSV.

    The CSV stores one row per MSA and adjacent year pair (year_1 -> year_2)
    with the raw and regression-adjusted IS areas of both years. This function
    pivots the table into one row per MSA with annual columns ``is_area_{year}``
    (raw) and ``is_area_adjust_{year}`` (adjusted), covering 1988-2020.

    The original MSA ``id`` is kept both as a column and as the DataFrame index.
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
    """Return the IS reduction (%) and recovery (%) rates after the 2008 crisis.

    Rates are computed from the raw IS percentage (IS area / total area * 100):
        reduction = ((rate_2008_2011 - rate_2005_2008) / rate_2005_2008) * 100
        recovery  = rate_2017_2020 / rate_2005_2008 * 100
    where each rate is the mean annual change of the IS percentage over three
    years. MSAs without a positive pre-crisis growth rate receive NaN.
    """
    array_total_area = df_annual_is['total_area'].to_numpy(dtype=float)

    def get_is_pct(year):
        column = f'is_area_{year}'
        assert column in df_annual_is.columns, f'{column} not found in IS area data'
        return df_annual_is[column].to_numpy(dtype=float) / array_total_area * 100.0

    is_increase_rate_2005_2008 = ((get_is_pct(PRE_CRISIS_END_YEAR)
                                   - get_is_pct(PRE_CRISIS_START_YEAR)) / 3.0)
    is_increase_rate_2008_2011 = ((get_is_pct(IMPACT_END_YEAR)
                                   - get_is_pct(PRE_CRISIS_END_YEAR)) / 3.0)
    is_increase_rate_2017_2020 = ((get_is_pct(RECOVERY_END_YEAR)
                                   - get_is_pct(RECOVERY_END_YEAR - 3)) / 3.0)

    with np.errstate(divide='ignore', invalid='ignore'):
        array_reduction_rate = ((is_increase_rate_2008_2011 - is_increase_rate_2005_2008)
                                / is_increase_rate_2005_2008 * 100.0)
        array_recovery_rate = (is_increase_rate_2017_2020
                               / is_increase_rate_2005_2008 * 100.0)

    return array_reduction_rate, array_recovery_rate


def read_msa_population(filename=MSA_POPULATION_CSV):
    """Read the BEA MSA population table (wide format: GeoFips + years)."""
    df_msa_pop = pd.read_csv(filename, encoding='latin1', skiprows=5)
    assert 'GeoFips' in df_msa_pop.columns, f'Unexpected population table layout: {filename}'
    df_msa_pop['GeoFips'] = (df_msa_pop['GeoFips'].astype(str)
                             .str.strip().str.strip('"'))
    return df_msa_pop


def extract_msa_population(df_msa, df_msa_pop, year=POPULATION_YEAR):
    """Extract the MSA population (thousands) of a single year.

    MSAs are matched to the BEA table by CBSAFP == GeoFips. MSAs without a
    matching FIPS code (renamed / re-delineated CBSAs) receive NaN and are
    dropped later, which reproduces the original "remove MSAs with all-NaN
    population" mask.
    """
    column = str(int(year))
    assert column in df_msa_pop.columns, f'{column} not found in population table'

    df_pop_indexed = df_msa_pop.drop_duplicates(subset='GeoFips').set_index('GeoFips')
    array_pop = df_pop_indexed[column].reindex(df_msa['CBSAFP'].astype(str).to_numpy())
    array_pop = pd.to_numeric(array_pop, errors='coerce').to_numpy(dtype=float)

    # convert the population to thousands
    return array_pop / 1000.0


def assign_population_category(array_population):
    """Assign the 4 MSA size categories based on the 2020 population (thousands).

    NaN population values fall into category 0 (unclassified).
    """
    array_category = np.zeros(len(array_population), dtype=int)
    array_category[array_population < 250] = 1
    array_category[(array_population >= 250) & (array_population < 500)] = 2
    array_category[(array_population >= 500) & (array_population < 1000)] = 3
    array_category[array_population >= 1000] = 4
    return array_category


def prepare_msa_analysis_dataframe(flag_mask_micropolitan=True):
    """Build the analysis-ready MSA dataframe used by the boxplots and tests.

    Returns a dataframe with the MSA identity columns, ``is_reduction_rate_fc``,
    ``is_recovery_rate_fc``, ``population_2020`` and ``population_category``.
    MSAs without a 2020 population record are removed.
    """
    df_annual_is = load_msa_annual_is_data(flag_mask_micropolitan=flag_mask_micropolitan)

    array_reduction_rate, array_recovery_rate = calculate_fc_reduction_recovery_rates(df_annual_is)
    df_msa_pop = read_msa_population()
    array_population = extract_msa_population(df_annual_is, df_msa_pop, year=POPULATION_YEAR)

    df_analysis_ready = df_annual_is.copy()
    df_analysis_ready['is_reduction_rate_fc'] = array_reduction_rate
    df_analysis_ready['is_recovery_rate_fc'] = array_recovery_rate
    df_analysis_ready['population_2020'] = array_population
    df_analysis_ready['population_category'] = assign_population_category(array_population)

    # remove the MSAs without a population record
    mask_nan = ~np.isfinite(array_population)
    df_analysis_ready = (df_analysis_ready.loc[~mask_nan]
                         .reset_index(drop=True))

    return df_analysis_ready


# ---------------------------------------------------------------------------
# Boxplot
# ---------------------------------------------------------------------------
def manuscript_boxplot_reduction_recovery_msa_size(df_analysis_ready,
                                                   tick_labels=None,
                                                   ax_plot=None,
                                                   fig_size=(16, 12),
                                                   x_attribute='population_category',
                                                   boxplot_alpha=1.0,
                                                   x_tick_label_size=28,
                                                   y_tick_label_size=28,
                                                   axis_label_size=32,
                                                   y_axis_scale='linear',
                                                   showfliers=True,
                                                   y_lim=None,
                                                   title='MSA population vs IS reduction rate',
                                                   x_label='MSA population (thousands in 2020)',
                                                   y_label='IS reduction rate (%)',
                                                   y_attribute='is_reduction_rate_fc',
                                                   legend_size=24):
    """
        plot the boxplot between the MSA size and the reduction/recovery rate

        :param df_analysis_ready: dataframe returned by prepare_msa_analysis_dataframe
        :param tick_labels: x tick labels, defaults to the four population categories
        :param ax_plot: existing axis to draw on, a new figure is created if None
        :param fig_size:
        :param x_attribute:
        :param boxplot_alpha:
        :param x_tick_label_size:
        :param y_tick_label_size:
        :param axis_label_size:
        :param y_axis_scale:
        :param showfliers:
        :param y_lim:
        :param title:
        :param x_label:
        :param y_label:
        :param y_attribute:
        :param legend_size:
        :return:
    """
    sns.set_style(style="white")
    plt.rcParams['font.family'] = 'Arial'

    if ax_plot is None:
        figure, ax_plot = plt.subplots(nrows=1, ncols=1, figsize=fig_size)

    title_size = 26
    mean_point_marker_size = 18
    filter_point_marker_size = 16

    tick_length = 4
    axes_line_width = 2.0
    box_line_width = 3.0

    for spine in ax_plot.spines.values():
        spine.set_linewidth(axes_line_width)  # Set the desired width here

    sns.boxplot(data=df_analysis_ready,
                x=x_attribute,
                y=y_attribute,
                boxprops=dict(linewidth=box_line_width,
                              alpha=boxplot_alpha,
                              facecolor='none'),
                showmeans=True,
                whiskerprops=dict(linestyle='-', linewidth=box_line_width),
                medianprops=dict(linewidth=box_line_width),
                capprops=dict(linewidth=box_line_width),
                meanprops=dict(markersize=mean_point_marker_size,
                               markeredgecolor='black',
                               markerfacecolor='black',
                               marker='o', ),
                showfliers=showfliers,
                fliersize=filter_point_marker_size,
                flierprops={"marker": "^", "markeredgecolor": "black", "markersize": 12, "markerfacecolor": "black"},
                width=0.5,
                dodge="auto",
                saturation=1.0,
                ax=ax_plot,
                )

    if tick_labels is None:
        tick_labels = ['< 250k', '250k-500k', '500k-1M', '> 1M']
    ax_plot.set_xticks(ticks=np.arange(0, len(tick_labels)), labels=tick_labels)

    ax_plot.set_yscale(y_axis_scale)

    ax_plot.tick_params('x', labelsize=x_tick_label_size, direction='out', length=tick_length,
                        width=axes_line_width, top=False, which='major', rotation=0)
    ax_plot.tick_params('y', labelsize=y_tick_label_size, direction='out', length=tick_length,
                        width=axes_line_width, left=True, which='major', rotation=0)

    ax_plot.set_xlabel(x_label, size=axis_label_size)
    ax_plot.set_ylabel(y_label, size=axis_label_size)

    ax_plot.set_ylim(y_lim)

    ax_plot.set_title(title, size=title_size)

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------
def conduct_anova_test_pop(df_analysis_ready, attribute_name):
    """
        conduct the ANOVA test and Tukey's HSD test between the MSA size and the reduction/recovery rate.

        Besides the ANOVA p-value, this function also reports:
          - effect sizes (eta2 and the less-biased omega2) for the one-way ANOVA;
          - a non-parametric Kruskal-Wallis test (with epsilon2 effect size), which does not assume normality;
          - a continuous log10(population) OLS regression with state-clustered robust standard errors
            (accounts for the fact that MSAs within the same state are not independent), when the
            'population_2020' column is available.

        :param df_analysis_ready:
        :param attribute_name:
        :return:
    """

    group1 = df_analysis_ready[df_analysis_ready['population_category'] == 1][attribute_name]
    group2 = df_analysis_ready[df_analysis_ready['population_category'] == 2][attribute_name]
    group3 = df_analysis_ready[df_analysis_ready['population_category'] == 3][attribute_name]
    group4 = df_analysis_ready[df_analysis_ready['population_category'] == 4][attribute_name]

    groups = [group1.to_numpy(), group2.to_numpy(), group3.to_numpy(), group4.to_numpy()]

    stat, p_value = f_oneway(group1, group2, group3, group4)
    print(f"\n[{attribute_name}] ANOVA F-statistic: {stat:.4f}, p-value: {p_value:.4f}")

    ## effect sizes of the one-way ANOVA
    k = len(groups)
    N = sum(len(g) for g in groups)
    grand_mean = np.concatenate(groups).mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = sum(((g - grand_mean) ** 2).sum() for g in groups)
    ss_within = ss_total - ss_between
    eta_squared = ss_between / ss_total
    # omega2 is the less-biased version of eta2 (Hays' formula), recommended over eta2
    omega_squared = (ss_between - (k - 1) * ss_within / (N - k)) / (ss_total + ss_within / (N - k))
    print(f"ANOVA effect sizes: eta2 = {eta_squared:.4f}, omega2 = {omega_squared:.4f}")

    ## non-parametric Kruskal-Wallis test (no normality assumption)
    kw_stat, kw_p = stats.kruskal(*groups)
    epsilon_squared = (kw_stat - k + 1) / (N - k)
    print(f"Kruskal-Wallis: H = {kw_stat:.4f}, p-value = {kw_p:.4f}, epsilon2 = {epsilon_squared:.4f}")

    if p_value <= 0.05:
        print("ANOVA is significant. Performing Tukey's HSD test for pairwise comparisons.")

        # Use statsmodels for Tukey's HSD test
        tukey = pairwise_tukeyhsd(endog=df_analysis_ready[attribute_name],
                                  groups=df_analysis_ready['population_category'],
                                  alpha=0.05)
        print(tukey.summary())
    else:
        print("ANOVA is not significant, no need for post-hoc test")

    ## continuous log10(population) regression with state-clustered robust standard errors
    if 'population_2020' in df_analysis_ready.columns:
        df_reg = df_analysis_ready[[attribute_name, 'population_2020']].copy()
        df_reg['log10_pop'] = np.log10(df_reg['population_2020'])

        if 'NAME' in df_analysis_ready.columns:
            # MSA NAME follows the "City, ST" pattern; the last element is the state abbreviation
            df_reg['state'] = df_analysis_ready['NAME'].str.split(', ').str[-1].str[:2]

        df_reg = df_reg.dropna(subset=[attribute_name, 'log10_pop'])

        if 'state' in df_reg.columns and df_reg['state'].nunique() > 1:
            reg = smf.ols(f'{attribute_name} ~ log10_pop', df_reg).fit(cov_type='cluster',
                                                                        cov_kwds={'groups': df_reg['state']})
            print(f"OLS {attribute_name} ~ log10(population): slope = {reg.params['log10_pop']:.4f}, "
                  f"state-cluster robust p-value = {reg.pvalues['log10_pop']:.4f}, R2 = {reg.rsquared:.4f}")
        else:
            reg = smf.ols(f'{attribute_name} ~ log10_pop', df_reg).fit()
            print(f"OLS {attribute_name} ~ log10(population): slope = {reg.params['log10_pop']:.4f}, "
                  f"p-value = {reg.pvalues['log10_pop']:.4f}, R2 = {reg.rsquared:.4f}")
    ##


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    df_analysis_ready = prepare_msa_analysis_dataframe(flag_mask_micropolitan=True)

    array_population_category = df_analysis_ready['population_category'].to_numpy()
    print('MSAs per population category:', dict(zip(*np.unique(array_population_category,
                                                                return_counts=True))))

    # mean value of each category
    for attribute_name in ['is_reduction_rate_fc', 'is_recovery_rate_fc']:
        print(f'--- Mean of {attribute_name} by population_category ---')
        for category in sorted(POPULATION_CATEGORY_LABELS):
            values = df_analysis_ready.loc[df_analysis_ready['population_category'] == category,
                                           attribute_name]
            print(f'  Category {category} ({POPULATION_CATEGORY_LABELS[category]}): '
                  f'mean = {values.mean():.4f}, n = {values.count()}')

    ## boxplots (displayed only)
    manuscript_boxplot_reduction_recovery_msa_size(df_analysis_ready=df_analysis_ready,
                                                   ax_plot=None,
                                                   fig_size=(12, 10),
                                                   x_attribute='population_category',
                                                   boxplot_alpha=1.0,
                                                   x_tick_label_size=28,
                                                   y_tick_label_size=28,
                                                   axis_label_size=32,
                                                   y_axis_scale='linear',
                                                   showfliers=True,
                                                   y_lim=(0, 120),
                                                   title=None,
                                                   x_label='Population',
                                                   y_label='Recovery percentage (%)',
                                                   y_attribute='is_recovery_rate_fc',
                                                   legend_size=24)

    manuscript_boxplot_reduction_recovery_msa_size(df_analysis_ready=df_analysis_ready,
                                                   ax_plot=None,
                                                   fig_size=(12, 10),
                                                   x_attribute='population_category',
                                                   boxplot_alpha=1.0,
                                                   x_tick_label_size=28,
                                                   y_tick_label_size=28,
                                                   axis_label_size=32,
                                                   y_axis_scale='linear',
                                                   showfliers=True,
                                                   y_lim=(-100, 40),
                                                   title=None,
                                                   x_label='Population',
                                                   y_label='Reduction percentage (%)',
                                                   y_attribute='is_reduction_rate_fc',
                                                   legend_size=24)

    ## statistical tests
    conduct_anova_test_pop(df_analysis_ready=df_analysis_ready,
                           attribute_name='is_reduction_rate_fc')
    conduct_anova_test_pop(df_analysis_ready=df_analysis_ready,
                           attribute_name='is_recovery_rate_fc')


if __name__ == '__main__':
    main()
