"""
    IS increase contribution from expansion and intensification at the state level:
    annual contribution curves and serial-correlation-corrected trend tests

    1. Calculate the annual relative contribution of IS expansion and intensification
       to IS increase for each state, and plot the annual curves (7x7 panel map grid).
    2. Test whether the share of IS intensification significantly increased over the full
       1988-2020 record for each state, accounting for serial correlation (autocorrelation)
       in the annual time series.

    Data: results/isp_change_stats/state_level/state_is_area_change_adjust_cluster_1988_2020.csv
"""

import numpy as np
import os
from os.path import join, exists
import pandas as pd
import matplotlib.pyplot as plt
import pymannkendall as mk

rootpath = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def extract_is_increase_contribution_state(array_year_plot=None):
    """
    extract the annual IS increase contribution from expansion and intensification at the state level,
    directly from the state-level adjusted IS change area

    :param array_year_plot: array of the years defining the year-to-year pairs to be used
    :return: dataframe with year_1, year_2, prop_is_expansion, prop_is_intensification,
             state_name and state_short_name for each state
    """

    if array_year_plot is None:
        array_year_plot = np.arange(1988, 2021, 1)

    state_stats_folder = join(rootpath, 'results', 'isp_change_stats', 'state_level')
    df_is_change_sum_state_all = pd.read_csv(
        join(state_stats_folder, 'state_is_area_change_adjust_cluster_1988_2020.csv'))

    list_state_id = df_is_change_sum_state_all['id'].drop_duplicates().tolist()

    df_is_increase_prop_annual_total = pd.DataFrame()

    for state_id in list_state_id:
        df_state = df_is_change_sum_state_all[df_is_change_sum_state_all['id'] == state_id]

        state_name = df_state['NAME'].values[0]
        state_short_name = df_state['STUSPS'].values[0]

        # define the time period for the plot
        df_is_change_sum_plot = df_state[
            np.isin(df_state['year_1'].values, array_year_plot[0:-1])].sort_values('year_1').reset_index(drop=True)

        # proportion of IS expansion and intensification contributing to IS increase is increasing over time
        # (calculated from the adjusted IS change area)
        prop_is_expansion_annual = (df_is_change_sum_plot['area_is_expansion_adjust']
                                    / (df_is_change_sum_plot['area_is_expansion_adjust']
                                       + df_is_change_sum_plot['area_is_intensification_adjust']) * 100)
        prop_is_intensification_annual = (df_is_change_sum_plot['area_is_intensification_adjust']
                                          / (df_is_change_sum_plot['area_is_expansion_adjust']
                                             + df_is_change_sum_plot['area_is_intensification_adjust']) * 100)

        df_is_increase_prop_annual = pd.DataFrame(data={'year_1': df_is_change_sum_plot['year_1'].values,
                                                        'year_2': df_is_change_sum_plot['year_2'].values,
                                                        'prop_is_expansion': prop_is_expansion_annual.values,
                                                        'prop_is_intensification': prop_is_intensification_annual.values})

        df_is_increase_prop_annual['state_name'] = state_name
        df_is_increase_prop_annual['state_short_name'] = state_short_name

        print(f'state: {state_name}')

        df_is_increase_prop_annual_total = pd.concat([df_is_increase_prop_annual_total, df_is_increase_prop_annual], axis=0)

    return df_is_increase_prop_annual_total.reset_index(drop=True)


def plot_is_increase_contribution_for_each_state(df_is_increase_prop_annual_total,
                                                 super_x_label='Year',
                                                 super_y_label='Contribution to IS increase (%)',
                                                 flag_plot_vline=True):
    """
    Plot the IS increase contribution for each state

    :param df_is_increase_prop_annual_total:
    :param super_x_label:
    :param super_y_label:
    :return:
    """

    plt.rcParams['font.family'] = "Arial"

    list_state_name = df_is_increase_prop_annual_total['state_name'].unique().tolist()
    list_state_name.sort()

    fig, ax_plot = plt.subplots(ncols=7, nrows=7, figsize=(30, 24))

    tick_label_size = 20
    title_size = 22
    tick_length = 4

    line_width = 2.0
    linestyle = 'solid'

    for i_state in range(0, len(list_state_name), 1):
        state_name = list_state_name[i_state]

        ax_single_plot = ax_plot[int(i_state / 7), i_state % 7]

        array_x_plot = df_is_increase_prop_annual_total['year_2'].values[df_is_increase_prop_annual_total['state_name'] == state_name]
        array_y_prop_expansion = df_is_increase_prop_annual_total['prop_is_expansion'].values[df_is_increase_prop_annual_total['state_name'] == state_name]
        array_y_prop_intensification = df_is_increase_prop_annual_total['prop_is_intensification'].values[df_is_increase_prop_annual_total['state_name'] == state_name]

        ax_single_plot.plot(array_x_plot, array_y_prop_expansion,
                            label='IS expansion', color='#e40000',
                            marker='o', markersize=5,
                            linestyle=linestyle, linewidth=line_width)

        if flag_plot_vline:
            assert 2008 in array_x_plot, '2008 is not in the GDP year list'
            ax_single_plot.axvline(x=array_x_plot[array_x_plot == 2008][0],
                                   color='#fa7305',
                                   linestyle='dashed',
                                   linewidth=line_width+0.2)

        ax_single_plot.tick_params('x', labelsize=tick_label_size, direction='out', length=tick_length, bottom=True, which='major')
        ax_single_plot.tick_params('y', labelsize=tick_label_size, direction='out', length=tick_length, left=True, which='major',
                                   colors='#ff0000')

        ax2 = ax_single_plot.twinx()
        ax2.plot(array_x_plot, array_y_prop_intensification,
                 label='IS intensification', color='#a028ea',
                 marker='s', markersize=6,
                 linestyle=linestyle, linewidth=line_width
                 )

        ax2.tick_params('x', labelsize=tick_label_size, direction='out', length=tick_length, bottom=True, which='major')
        ax2.tick_params('y', labelsize=tick_label_size, direction='out', length=tick_length, left=False, which='major',
                        colors='#7e1e9c')

        ax_single_plot.set_title(f'{state_name}', size=title_size)

    plt.tight_layout()
    fig.subplots_adjust(left=0.05, right=0.98, top=0.95, bottom=0.05)

    fig.supxlabel(super_x_label, fontsize=20)
    fig.supylabel(super_y_label, fontsize=20)

    plt.show()


def lag1_serial_correlation(array_x):
    """
    Compute the lag-1 serial correlation (autocorrelation) coefficient of a 1-D time series.

    :param array_x: 1-D array-like time series
    :return: lag-1 Pearson correlation coefficient between x_t and x_{t-1}
    """

    array_x = np.asarray(array_x, dtype=float)
    array_x = array_x[~np.isnan(array_x)]

    if len(array_x) < 3:
        return np.nan

    return np.corrcoef(array_x[:-1], array_x[1:])[0, 1]


def run_mann_kendall_serial_correlation(array_x, alpha=0.05):
    """
    Run the serial-correlation-corrected Mann-Kendall trend tests on a 1-D time series.

    The plain Mann-Kendall test assumes serially independent observations. When the series is
    autocorrelated (serial correlation), the test inflates the significance of trends. Here two
    widely used variants that explicitly account for serial correlation are applied:

      1. Hamed & Rao (1998) modified Mann-Kendall test, which corrects the variance of the MK
         statistic for the effect of lag-1 serial correlation (variance-correction approach);
      2. Yue & Wang (2004) modified Mann-Kendall test, which removes the serial correlation
         through trend-free pre-whitening (TFPW) before applying the MK test.

    :param array_x: 1-D array-like time series
    :param alpha: significance level
    :return: dict with the lag-1 serial correlation, sample size and the two test results
    """

    array_x = np.asarray(array_x, dtype=float)
    array_x = array_x[~np.isnan(array_x)]

    result = {'r1': lag1_serial_correlation(array_x),
              'n': len(array_x)}

    if len(array_x) < 4:
        # too short to run the tests reliably
        for key in ('hr_trend', 'hr_slope', 'hr_p', 'hr_h',
                    'yw_trend', 'yw_slope', 'yw_p', 'yw_h'):
            result[key] = np.nan
        return result

    try:
        res_hr = mk.hamed_rao_modification_test(array_x, alpha=alpha)
        result['hr_trend'] = res_hr.trend
        result['hr_slope'] = res_hr.slope
        result['hr_p'] = res_hr.p
        # the Hamed-Rao variance correction can turn negative under strong serial correlation,
        # yielding an undefined (NaN) p-value; mark significance as undefined in that case
        result['hr_h'] = np.nan if np.isnan(res_hr.p) else res_hr.h
    except Exception:
        for key in ('hr_trend', 'hr_slope', 'hr_p', 'hr_h'):
            result[key] = np.nan

    try:
        res_yw = mk.yue_wang_modification_test(array_x, alpha=alpha)
        result['yw_trend'] = res_yw.trend
        result['yw_slope'] = res_yw.slope
        result['yw_p'] = res_yw.p
        result['yw_h'] = np.nan if np.isnan(res_yw.p) else res_yw.h
    except Exception:
        for key in ('yw_trend', 'yw_slope', 'yw_p', 'yw_h'):
            result[key] = np.nan

    return result


def test_is_intensification_share_trend_serial_correlation(df_is_increase_prop_annual_total,
                                                           alpha=0.05,
                                                           flag_print=True,
                                                           output_csv=None):
    """
    Test whether the share of IS intensification significantly increased over the full 1988-2020
    record for each state, using Mann-Kendall trend tests that account for serial correlation.

    The full-period (1988-2020) trend is tested because the aim is to assess whether IS
    intensification, as a share of IS increase, rose significantly following the 2008 financial
    crisis. Testing the whole record (rather than only the short post-2008 sub-series) keeps
    statistical power, while the serial-correlation correction guards against inflated
    significance caused by autocorrelation.

    :param df_is_increase_prop_annual_total: DataFrame produced by extract_is_increase_contribution_state,
                                             columns include year_2, prop_is_intensification,
                                             state_name, state_short_name
    :param alpha: significance level
    :param flag_print: whether to print a summary to the console
    :param output_csv: optional path to save the per-state result table
    :return: df_result with one row per state
    """

    list_state_name = df_is_increase_prop_annual_total['state_name'].unique().tolist()
    list_state_name.sort()

    list_rows = []

    for state_name in list_state_name:
        df_state = df_is_increase_prop_annual_total[
            df_is_increase_prop_annual_total['state_name'] == state_name].sort_values('year_2')

        array_share = df_state['prop_is_intensification'].values
        state_short_name = df_state['state_short_name'].values[0]

        res = run_mann_kendall_serial_correlation(array_share, alpha=alpha)

        list_rows.append({
            'state_name': state_name,
            'state_short_name': state_short_name,
            'n': res['n'],
            'r1': res['r1'],
            'hr_trend': res['hr_trend'],
            'hr_slope': res['hr_slope'],
            'hr_p': res['hr_p'],
            'hr_significant': res['hr_h'],
            'yw_trend': res['yw_trend'],
            'yw_slope': res['yw_slope'],
            'yw_p': res['yw_p'],
            'yw_significant': res['yw_h'],
        })

    df_result = pd.DataFrame(list_rows)

    if flag_print:
        mask_increase_hr = (df_result['hr_trend'] == 'increasing')
        mask_increase_yw = (df_result['yw_trend'] == 'increasing')

        n_total = len(df_result)

        n_sig_hr = int(np.sum(mask_increase_hr & (df_result['hr_significant'] == True)))
        n_sig_yw = int(np.sum(mask_increase_yw & (df_result['yw_significant'] == True)))

        print(f'\n===== Serial-correlation-corrected Mann-Kendall trend test =====')
        print(f'Period: 1988-2020 (full record); alpha = {alpha}')
        print(f'Number of states tested: {n_total}')
        print(f'States with a significant INCREASE in IS intensification share:')
        print(f'  Hamed-Rao (1998) variance correction : {n_sig_hr} / {n_total}')
        print(f'  Yue-Wang (2004) trend-free pre-whitening: {n_sig_yw} / {n_total}')

        list_sig_hr = df_result.loc[mask_increase_hr & (df_result['hr_significant'] == True), 'state_short_name'].tolist()
        list_sig_yw = df_result.loc[mask_increase_yw & (df_result['yw_significant'] == True), 'state_short_name'].tolist()

        print('  Significant (Hamed-Rao):', list_sig_hr)
        print('  Significant (Yue-Wang) :', list_sig_yw)

        print('\n  Per-state results (1988-2020):')
        print(df_result[['state_short_name', 'n', 'r1',
                         'hr_trend', 'hr_slope', 'hr_p', 'hr_significant',
                         'yw_trend', 'yw_slope', 'yw_p', 'yw_significant']].to_string(index=False))

    if output_csv is not None:
        if not exists(os.path.dirname(output_csv)):
            os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df_result.to_csv(output_csv, index=False)
        print(f'\nFull result table saved to: {output_csv}')

    return df_result


# def main():
if __name__ == '__main__':

    array_year_plot = np.arange(1988, 2021, 1)

    ##
    # annual relative contribution of IS expansion and intensification for each state
    df_is_increase_prop_annual_total = extract_is_increase_contribution_state(array_year_plot=array_year_plot)

    ##
    super_x_label = 'Year'
    super_y_label = 'Contribution to IS increase (%)'

    plot_is_increase_contribution_for_each_state(df_is_increase_prop_annual_total,
                                                 super_x_label=super_x_label,
                                                 super_y_label=super_y_label,
                                                 )

    ##
    # test whether the share of IS intensification significantly increased over the full 1988-2020
    # record for each state (to assess the post-2008 financial-crisis rise), using the
    # serial-correlation-corrected Mann-Kendall trend test
    output_csv = None

    df_is_intensification_share_trend = test_is_intensification_share_trend_serial_correlation(
        df_is_increase_prop_annual_total,
        alpha=0.05,
        flag_print=True,
        output_csv=output_csv)
