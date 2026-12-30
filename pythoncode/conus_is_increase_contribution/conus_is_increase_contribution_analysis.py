"""
    code to analyze and plot the CONUS IS increase contribution from expansion and intensification

    The proportion of IS expansion to IS increase is around 82.20 %
    The proportion of IS intensification to IS increase is around 17.80 %
    (mean of the annual proportions; the ratio of the summed areas gives 82.86 % / 17.14 %)

    From 1988 to 2020, the proportion of IS expansion to IS increase is decreasing over time,
    from around 85.73% in 1988 to around 75.72% in 2020
    The proportion of IS intensification to IS increase is increasing over time,
    from around 14.27% in 1988 to around 24.28% in 2020

    Noted that after bias adjustment, the relative contribution won't change (the regression is linear),
    while the absolute expansion/intensification areas do change.

    Data: results/isp_change_stats/conus_level/conus_is_area_change_adjust_cluster_1988_2020.csv
"""

import numpy as np
import os
from os.path import join
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.ticker as plticker
import matplotlib.ticker as ticker
from scipy import stats
import pymannkendall as mk

rootpath = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def get_prop_expansion_intensification(df_is_change_sum_conus_plot, flag_adjust=True):
    """
        calculate the annual proportion of IS expansion and intensification contributing to IS increase

        :param df_is_change_sum_conus_plot: CONUS IS change summary dataframe
        :param flag_adjust: True to use the adjusted area columns, False to use the mapped ones
        :return: dataframe with year_1, year_2 and the annual proportions
    """

    if flag_adjust:
        area_expansion = df_is_change_sum_conus_plot['area_is_expansion_adjust']
        area_intensification = df_is_change_sum_conus_plot['area_is_intensification_adjust']
    else:
        area_expansion = df_is_change_sum_conus_plot['area_is_expansion']
        area_intensification = df_is_change_sum_conus_plot['area_is_intensification']

    prop_is_expansion_annual = area_expansion / (area_expansion + area_intensification) * 100
    prop_is_intensification_annual = area_intensification / (area_expansion + area_intensification) * 100

    df_contribution = pd.DataFrame({
        'year_1': df_is_change_sum_conus_plot['year_1'].values,
        'year_2': df_is_change_sum_conus_plot['year_2'].values,
        'prop_is_expansion_annual': prop_is_expansion_annual.values,
        'prop_is_intensification_annual': prop_is_intensification_annual.values})

    return df_contribution


def print_annual_contribution(df_contribution_mapped, df_contribution_adjust):
    """
        print the annual proportion of IS expansion and intensification for both mapped and adjusted areas

        :param df_contribution_mapped: contribution dataframe based on mapped areas
        :param df_contribution_adjust: contribution dataframe based on adjusted areas
    """

    print('Annual proportion of IS expansion and intensification (mapped vs. adjusted):')
    print(f'{"year_1":<8}{"year_2":<8}'
          f'{"mapped_exp":>12}{"mapped_int":>12}'
          f'{"adjust_exp":>12}{"adjust_int":>12}')
    for i in range(0, len(df_contribution_mapped)):
        print(f'{int(df_contribution_mapped["year_1"].values[i]):<8d}'
              f'{int(df_contribution_mapped["year_2"].values[i]):<8d}'
              f'{df_contribution_mapped["prop_is_expansion_annual"].values[i]:>12.2f}'
              f'{df_contribution_mapped["prop_is_intensification_annual"].values[i]:>12.2f}'
              f'{df_contribution_adjust["prop_is_expansion_annual"].values[i]:>12.2f}'
              f'{df_contribution_adjust["prop_is_intensification_annual"].values[i]:>12.2f}')


def print_contribution_summary(df_is_change_sum_conus_plot,
                               df_contribution_mapped,
                               df_contribution_adjust,
                               label=None):
    """
        print the mean annual proportion and the ratio of the summed areas

        :param df_is_change_sum_conus_plot: CONUS IS change summary dataframe
        :param df_contribution_mapped: contribution dataframe based on mapped areas
        :param df_contribution_adjust: contribution dataframe based on adjusted areas
        :param label: optional label prefix for the output
    """

    prefix = f'[{label}] ' if label else ''

    for tag, df_contribution, suffix in [('mapped', df_contribution_mapped, ''),
                                         ('adjusted', df_contribution_adjust, '_adjust')]:
        prop_expansion_mean = np.nanmean(df_contribution['prop_is_expansion_annual'].values)
        prop_intensification_mean = np.nanmean(df_contribution['prop_is_intensification_annual'].values)

        area_expansion = df_is_change_sum_conus_plot[f'area_is_expansion{suffix}']
        area_intensification = df_is_change_sum_conus_plot[f'area_is_intensification{suffix}']
        prop_expansion_total = area_expansion.sum() / (area_expansion.sum() + area_intensification.sum()) * 100
        prop_intensification_total = area_intensification.sum() / (area_expansion.sum() + area_intensification.sum()) * 100

        print(f'{prefix}{tag} - mean annual proportion: '
              f'expansion {prop_expansion_mean:.2f} %, intensification {prop_intensification_mean:.2f} %')
        print(f'{prefix}{tag} - total summed area ratio: '
              f'expansion {prop_expansion_total:.2f} %, intensification {prop_intensification_total:.2f} %')


def run_mann_kendall_tests(df_contribution, label=None):
    """
        run the Mann-Kendall trend test (original, Hamed-Rao, Yue-Wang, pre-whitening)
        on the annual proportion of IS expansion and intensification

        :param df_contribution: contribution dataframe
        :param label: optional label prefix for the output
    """

    prefix = f'[{label}] ' if label else ''

    print(f'{prefix}Mann-Kendall tests corrected for serial correlation:')
    for nm, x in [('IS expansion proportion', df_contribution['prop_is_expansion_annual'].values),
                  ('IS intensification proportion', df_contribution['prop_is_intensification_annual'].values)]:
        o = mk.original_test(x)
        h = mk.hamed_rao_modification_test(x)
        yw = mk.yue_wang_modification_test(x)
        pw = mk.pre_whitening_modification_test(x)
        print(f'{prefix}{nm}: Sen slope {o.slope:.3f} %/yr | '
              f'original p={o.p:.2g} | Hamed-Rao p={h.p:.2g} | '
              f'Yue-Wang p={yw.p:.2g} | pre-whitened p={pw.p:.2g}')


def print_expansion_intensification_reduction_recovery(df_is_change_sum_conus_plot, flag_adjust=False, label=None):
    """
        print the average IS expansion and intensification area change for
        2005-2008 (before the financial crisis), 2008-2011 (after the financial crisis),
        and 2017-2020 (recovery period), and calculate the reduction and recovery percentage

        reduction percentage = (mean_2008_2011 - mean_2005_2008) / mean_2005_2008 * 100
        recovery percentage = mean_2017_2020 / mean_2005_2008 * 100

        :param df_is_change_sum_conus_plot: dataframe with 'year_1' and area columns
        :param flag_adjust: whether to use the adjusted area columns
        :param label: optional label prefix for the output
    """

    prefix = f'[{label}] ' if label else ''

    col_expansion = 'area_is_expansion_adjust' if flag_adjust else 'area_is_expansion'
    col_intensification = 'area_is_intensification_adjust' if flag_adjust else 'area_is_intensification'

    mask_2005_2008 = (df_is_change_sum_conus_plot['year_1'] >= 2005) & (df_is_change_sum_conus_plot['year_1'] < 2008)
    mask_2008_2011 = (df_is_change_sum_conus_plot['year_1'] >= 2008) & (df_is_change_sum_conus_plot['year_1'] < 2011)
    mask_2017_2020 = (df_is_change_sum_conus_plot['year_1'] >= 2017) & (df_is_change_sum_conus_plot['year_1'] < 2020)

    expansion_2005_2008 = df_is_change_sum_conus_plot[col_expansion][mask_2005_2008].mean() / 1000 / 1000
    expansion_2008_2011 = df_is_change_sum_conus_plot[col_expansion][mask_2008_2011].mean() / 1000 / 1000
    expansion_2017_2020 = df_is_change_sum_conus_plot[col_expansion][mask_2017_2020].mean() / 1000 / 1000

    intensification_2005_2008 = df_is_change_sum_conus_plot[col_intensification][mask_2005_2008].mean() / 1000 / 1000
    intensification_2008_2011 = df_is_change_sum_conus_plot[col_intensification][mask_2008_2011].mean() / 1000 / 1000
    intensification_2017_2020 = df_is_change_sum_conus_plot[col_intensification][mask_2017_2020].mean() / 1000 / 1000

    expansion_reduction = (expansion_2008_2011 - expansion_2005_2008) / expansion_2005_2008 * 100
    expansion_recovery = expansion_2017_2020 / expansion_2005_2008 * 100

    intensification_reduction = (intensification_2008_2011 - intensification_2005_2008) / intensification_2005_2008 * 100
    intensification_recovery = intensification_2017_2020 / intensification_2005_2008 * 100

    print(f'{prefix}Average IS expansion area change:')
    print(f'  2005-2008: {expansion_2005_2008:.4f} km^2/year')
    print(f'  2008-2011: {expansion_2008_2011:.4f} km^2/year')
    print(f'  2017-2020: {expansion_2017_2020:.4f} km^2/year')
    print(f'{prefix}IS expansion reduction: {expansion_reduction:.4f} %')
    print(f'{prefix}IS expansion recovery: {expansion_recovery:.4f} %')

    print(f'{prefix}Average IS intensification area change:')
    print(f'  2005-2008: {intensification_2005_2008:.4f} km^2/year')
    print(f'  2008-2011: {intensification_2008_2011:.4f} km^2/year')
    print(f'  2017-2020: {intensification_2017_2020:.4f} km^2/year')
    print(f'{prefix}IS intensification reduction: {intensification_reduction:.4f} %')
    print(f'{prefix}IS intensification recovery: {intensification_recovery:.4f} %')


def plot_contribution_expansion_intensification(df_contribution,
                                                title=None,
                                                flag_plot_vline=True,
                                                flag_plot_fit=False,
                                                output_flag=False,
                                                output_path=None,
                                                show_flag=True):
    """
        plot the annual proportion of IS expansion and intensification in contributing the IS increase
        (expansion on the left y-axis, intensification on the right y-axis)

        :param df_contribution: contribution dataframe containing 'year_2',
                                'prop_is_expansion_annual' and 'prop_is_intensification_annual'
        :param title: optional figure title
        :param flag_plot_vline: whether to plot the vertical dashed line at 2008
        :param flag_plot_fit: whether to plot the Theil-Sen regression line
        :param output_flag: whether to save the figure
        :param output_path: path of the saved figure (used when output_flag is True)
        :param show_flag: whether to show the figure
    """

    list_year = df_contribution['year_2'].values
    prop_is_expansion_annual = df_contribution['prop_is_expansion_annual'].values
    prop_is_intensification_annual = df_contribution['prop_is_intensification_annual'].values

    # Theil-Sen regression (optional)
    array_theilslopes = np.arange(0, len(prop_is_expansion_annual), 1)
    array_theilslopes = array_theilslopes - np.nanmean(array_theilslopes)   # force the line to always pass through the mean of x

    (slope_expansion,
     intercept_expansion,
     lo_ci_expansion,
     hi_ci_expansion) = stats.theilslopes(prop_is_expansion_annual, array_theilslopes, alpha=0.95, method='joint')

    (slope_intensification,
     intercept_intensification,
     lo_ci_intensification,
     hi_ci_intensification) = stats.theilslopes(prop_is_intensification_annual, array_theilslopes, alpha=0.95, method='joint')

    array_expansion_hi_ci = intercept_expansion + hi_ci_expansion * array_theilslopes
    array_expansion_lo_ci = intercept_expansion + lo_ci_expansion * array_theilslopes
    array_expansion_ori_reg = intercept_expansion + slope_expansion * array_theilslopes

    array_intensification_hi_ci = intercept_intensification + hi_ci_intensification * array_theilslopes
    array_intensification_lo_ci = intercept_intensification + lo_ci_intensification * array_theilslopes
    array_intensification_ori_reg = intercept_intensification + slope_intensification * array_theilslopes

    ##
    # plot the relative proportion of IS expansion and intensification in contributing the IS increase

    plt.rcParams['font.family'] = 'Arial'

    fig, ax_plot = plt.subplots(ncols=1, nrows=1, figsize=(14, 8))

    tick_label_size = 30
    title_size = 22
    tick_length = 8

    line_width = 3.0
    linestyle = 'solid'

    for spine in ax_plot.spines.values():
        spine.set_linewidth(3.0)

    ax_plot.plot(list_year, prop_is_expansion_annual,
                 label='IS expansion', color='#e40000',
                 marker='o', markersize=13,
                 linestyle=linestyle, linewidth=line_width)

    if flag_plot_fit:
        ax_plot.plot(list_year, array_expansion_ori_reg, color='#ff0000',
                     linestyle=linestyle, linewidth=line_width)
        ax_plot.fill_between(list_year, array_expansion_hi_ci, array_expansion_lo_ci,
                             color='#ff0000', alpha=0.2)

    # IS intensification plotted on the right Y-axis
    ax2 = ax_plot.twinx()
    ax2.plot(list_year, prop_is_intensification_annual,
             label='IS intensification', color='#a028ea',
             marker='s', markersize=14,
             linestyle=linestyle, linewidth=line_width)

    if flag_plot_fit:
        ax2.plot(list_year, array_intensification_ori_reg, color='#7e1e9c',
                 linestyle=linestyle, linewidth=line_width)
        ax2.fill_between(list_year, array_intensification_hi_ci, array_intensification_lo_ci,
                         color='#7e1e9c', alpha=0.2)

    ax_plot.tick_params('x', labelsize=tick_label_size, direction='out',
                        length=tick_length, bottom=True, which='major',
                        width=2.5)
    ax_plot.tick_params('y', labelsize=tick_label_size, direction='out',
                        length=tick_length, left=True, which='major',
                        width=2.5, colors='#ff0000')
    ax_plot.set_ylim(50, 93)
    ax_plot.set_yticks(np.arange(50, 93, 10))

    # configure the right Y-axis (IS intensification)
    ax2.spines['top'].set_visible(False)
    ax2.spines['bottom'].set_visible(False)
    ax2.spines['left'].set_visible(False)
    ax2.spines['right'].set_linewidth(3.0)
    ax2.set_ylim(10, 40)
    ax2.set_yticks(np.array([10, 15, 20, 25]))
    ax2.tick_params('y', labelsize=tick_label_size, direction='out',
                    length=tick_length, left=False, right=True, which='major',
                    width=2.5, colors='#7e1e9c')

    ax_plot.xaxis.set_major_locator(plticker.MultipleLocator(base=2.0))
    # Create a FuncFormatter to change the four-digit year to two-digit year
    ax_plot.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{int(x) % 100:02d}'))

    if flag_plot_vline:
        assert 2008 in list_year, '2008 is not in the GDP year list'
        ax_plot.axvline(x=list_year[list_year == 2008][0],
                        color='#fa7305',
                        linestyle='dashed',
                        linewidth=3.5)

    if title is not None:
        ax_plot.set_title(title, fontsize=title_size)

    plt.tight_layout()

    if output_flag:
        if output_path is None:
            output_path = join(rootpath, 'results', 'isp_change_stats', 'conus_level',
                               'relative_contribution_IS_expansion_intensification_conus.jpg')
        fig.savefig(output_path, dpi=600, bbox_inches='tight')

    if show_flag:
        plt.show()

    return fig


# def main():
if __name__ == '__main__':

    # load the CONUS-level IS change statistics (mapped and adjusted areas, 1988-2020)
    conus_stats_folder = join(rootpath, 'results', 'isp_change_stats', 'conus_level')

    # define the time period for the analysis
    array_year_plot = np.arange(1988, 2021, 1)

    df_is_change_sum_conus = pd.read_csv(join(conus_stats_folder, 'conus_is_area_change_adjust_cluster_1988_2020.csv'))

    # adjust to the years to be plotted (32 annual pairs, year_1 from 1988 to 2019)
    df_is_change_sum_conus_plot = df_is_change_sum_conus[
        np.isin(df_is_change_sum_conus['year_1'].values, array_year_plot[0:-1])].copy().reset_index(drop=True)

    ##
    # proportion of IS expansion and intensification based on mapped and adjusted areas
    df_contribution_mapped = get_prop_expansion_intensification(df_is_change_sum_conus_plot=df_is_change_sum_conus_plot,
                                                                flag_adjust=False)
    df_contribution_adjust = get_prop_expansion_intensification(df_is_change_sum_conus_plot=df_is_change_sum_conus_plot,
                                                                flag_adjust=True)

    print_annual_contribution(df_contribution_mapped=df_contribution_mapped,
                              df_contribution_adjust=df_contribution_adjust)

    print()
    print_contribution_summary(df_is_change_sum_conus_plot=df_is_change_sum_conus_plot,
                               df_contribution_mapped=df_contribution_mapped,
                               df_contribution_adjust=df_contribution_adjust,
                               label='CONUS IS increase contribution')

    # Mann-Kendall tests on the adjusted annual proportion
    print()
    run_mann_kendall_tests(df_contribution=df_contribution_adjust,
                           label='adjusted')

    # print the average IS expansion and intensification area change and the reduction/recovery percentage
    print()
    print_expansion_intensification_reduction_recovery(df_is_change_sum_conus_plot=df_is_change_sum_conus_plot,
                                                       flag_adjust=False,
                                                       label='mapped')

    print()
    print_expansion_intensification_reduction_recovery(df_is_change_sum_conus_plot=df_is_change_sum_conus_plot,
                                                       flag_adjust=True,
                                                       label='adjusted')

    # plot the relative proportion of IS expansion and intensification in contributing the IS increase
    # (using the adjusted IS areas)
    plot_contribution_expansion_intensification(df_contribution=df_contribution_adjust,
                                                title='Proportion contribution with adjusted IS area',
                                                flag_plot_vline=True,
                                                flag_plot_fit=False,
                                                output_flag=False,
                                                output_path=None)
