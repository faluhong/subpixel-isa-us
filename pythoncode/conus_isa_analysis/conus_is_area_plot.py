"""
    plot the CONUS impervious surface area change

    the mapped and adjusted (with 95% confidence interval) IS area change
    statistics are read directly from the summary CSV file
    (results/isp_change_stats/conus_level/conus_is_area_change_adjust_1988_2020.csv),
    no .npy stack or regression adjustment is needed at plot time
"""

import os
from os.path import join
import sys
import numpy as np
import pandas as pd

rootpath = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))
path_pythoncode = join(rootpath, 'pythoncode')
for path in (rootpath, path_pythoncode):
    if path not in sys.path:
        sys.path.append(path)

from pythoncode.conus_isa_analysis.utils_plot_is_area import manuscript_is_area_plot
from pythoncode.conus_isa_financial_crisis_resilience.utils_print_red_rec import (print_is_reduction_recovery,
                                                                                  print_adjust_is_area_change_stats)

ATLANTA_MSA_GEOID = 12060  # Atlanta-Sandy Springs-Roswell, GA
HOUSTON_MSA_GEOID = 26420  # Houston-The Woodlands-Sugar Land, TX


def _select_years_and_sort(df_is_change_sum, array_year_plot):
    """
        select the rows of the plotted years (year_1 covers 1988-2019 for the 1988-2020 period)
        and sort by year_1
    """
    df_is_change_sum_plot = df_is_change_sum[
        np.isin(df_is_change_sum['year_1'].values, array_year_plot[0:-1])].copy()
    df_is_change_sum_plot = df_is_change_sum_plot.sort_values('year_1').reset_index(drop=True)
    return df_is_change_sum_plot


def get_conus_is_change_summary_data(conus_stats_folder, array_year_plot):
    """
        read the map-based and adjusted CONUS IS area change summary CSV

        :param conus_stats_folder: folder of the CONUS IS change summary CSV
                                   (results/isp_change_stats/conus_level)
        :param array_year_plot: array of the years to be plotted, e.g. 1988-2020
        :return: dataframe of the CONUS IS area change summary for the plotted years
    """

    csv_filename = join(conus_stats_folder, 'conus_is_area_change_adjust_1988_2020.csv')
    df_is_change_sum_conus = pd.read_csv(csv_filename)

    df_is_change_sum_conus_plot = _select_years_and_sort(df_is_change_sum_conus, array_year_plot)

    return df_is_change_sum_conus_plot


def get_state_is_change_summary_data(state_stats_folder, state_name, array_year_plot):
    """
        read the map-based and adjusted state IS area change summary CSV

        :param state_stats_folder: folder of the state IS change summary CSV
                                   (results/isp_change_stats/state_level)
        :param state_name: state name in the NAME column, e.g. 'California', 'Texas'
        :param array_year_plot: array of the years to be plotted, e.g. 1988-2020
        :return: dataframe of the state IS area change summary for the plotted years
    """

    csv_filename = join(state_stats_folder, 'state_is_area_change_adjust_1988_2020.csv')
    df_state = pd.read_csv(csv_filename)
    df_state_plot = df_state[df_state['NAME'] == state_name]

    return _select_years_and_sort(df_state_plot, array_year_plot)


def get_msa_is_change_summary_data(msa_stats_folder, geoid, array_year_plot):
    """
        read the map-based and adjusted MSA IS area change summary CSV

        :param msa_stats_folder: folder of the MSA IS change summary CSV
                                 (results/isp_change_stats/msa_level)
        :param geoid: CBSA/GEOID of the metropolitan statistical area,
                      e.g. 12060 (Atlanta), 26420 (Houston)
        :param array_year_plot: array of the years to be plotted, e.g. 1988-2020
        :return: dataframe of the MSA IS area change summary for the plotted years
    """

    csv_filename = join(msa_stats_folder, 'msa_m1_is_area_change_adjust_1988_2020.csv')
    df_msa = pd.read_csv(csv_filename)
    df_msa_plot = df_msa[df_msa['GEOID'].astype(str) == str(geoid)]

    return _select_years_and_sort(df_msa_plot, array_year_plot)


def plot_region_is_area_change(df_is_change_sum_plot,
                               title,
                               figsize=(34, 7),
                               xlim=None,
                               ylim_1=None,
                               ylim_2=None,
                               ylim_3=None,
                               sns_style='white',
                               legend_flag=True,
                               plot_flag='area',
                               flag_highlight_2008=False,
                               fill_alpha=0.3,
                               output_flag=False,
                               output_filename=None):
    """
        plot the adjusted IS area change of one region (CONUS, a state, or an MSA)
        with 95% CI, using the manuscript_is_area_plot function.
        The IS intensification is separated into the third panel.

        :param df_is_change_sum_plot: region IS area change summary dataframe
        :param title: region title prefix, e.g. 'CONUS ISP', 'California ISP', 'Atlanta MSA ISP'
    """

    title_1 = f'{title}: IS area change'
    title_2 = f'{title}: year-to-year IS area change'
    title_3 = f'{title}: IS intensification'

    manuscript_is_area_plot(df_is_change_sum_plot,
                            title_1,
                            title_2,
                            title_3=title_3,
                            figsize=figsize,
                            xlim=xlim, ylim_1=ylim_1, ylim_2=ylim_2, ylim_3=ylim_3,
                            output_flag=output_flag,
                            output_filename=output_filename,
                            sns_style=sns_style,
                            legend_flag=legend_flag,
                            plot_flag=plot_flag,
                            flag_highlight_2008=flag_highlight_2008,
                            flag_adjust_with_ci=True,
                            fill_alpha=fill_alpha,
                            flag_focus_on_growth_types=True,
                            flag_separate_intensification=True,
                            )


if __name__ == '__main__':

    title = 'CONUS ISP'

    conus_stats_folder = join(rootpath, 'results', 'isp_change_stats', 'conus_level')

    print(title)

    # define the time period for the plot
    array_year_plot = np.arange(1988, 2021, 1)

    # read the mapped and adjusted CONUS IS area change summary directly from the CSV
    df_is_change_sum_conus_plot = get_conus_is_change_summary_data(conus_stats_folder=conus_stats_folder,
                                                                   array_year_plot=array_year_plot)

    # the adjusted IS area and change statistics with 95% CI are already stored in the CSV
    df_is_change_sum_conus_plot_adjust = df_is_change_sum_conus_plot
    ##
    print('CONUS IS area change stats summary:')
    print_is_reduction_recovery(df_is_change_sum_conus_plot)

    print()

    print('Adjusted CONUS IS area change stats summary:')
    print_adjust_is_area_change_stats(df_is_change_sum_conus_plot_adjust=df_is_change_sum_conus_plot_adjust)
    ##
    # plot the IS change

    title_1 = f'{title}: IS area change'
    title_2 = f'{title}: year-to-year IS area change'

    # 3 panels (area / change types / IS intensification) need a wider figure to avoid overlapping x ticks
    figsize = (40, 8)
    xlim = None
    ylim_1 = None
    ylim_2 = None

    sns_style = 'white'
    legend_flag = True
    plot_flag = 'area'
    flag_highlight_2008 = False

    # plot the mapped IS area change
    manuscript_is_area_plot(df_is_change_sum_conus_plot,
                            title_1, title_2,
                            figsize=figsize,
                            xlim=xlim, ylim_1=ylim_1, ylim_2=ylim_2,
                            output_flag=False,
                            output_filename=None,
                            sns_style=sns_style,
                            legend_flag=legend_flag,
                            plot_flag=plot_flag,
                            flag_highlight_2008=flag_highlight_2008,
                            flag_focus_on_growth_types=True,
                            flag_separate_intensification=True)

    # plot the adjusted IS area with uncertainty interval
    manuscript_is_area_plot(df_is_change_sum_conus_plot_adjust,
                            title_1,
                            title_2,
                            figsize=figsize,
                            xlim=xlim, ylim_1=ylim_1, ylim_2=ylim_2,
                            output_flag=False,
                            output_filename=None,
                            sns_style=sns_style,
                            legend_flag=legend_flag,
                            plot_flag=plot_flag,
                            flag_highlight_2008=flag_highlight_2008,
                            flag_adjust_with_ci=True,
                            fill_alpha=0.3,
                            flag_focus_on_growth_types=True,
                            flag_separate_intensification=True,
                            )

    # ------------------------------------------------------------------
    # State (California, Texas) and MSA (Atlanta, Houston) IS area change
    # ------------------------------------------------------------------
    state_stats_folder = join(rootpath, 'results', 'isp_change_stats', 'state_level')
    msa_stats_folder = join(rootpath, 'results', 'isp_change_stats', 'msa_level')

    dict_region_is_change_sum = {
        'California ISP': get_state_is_change_summary_data(state_stats_folder=state_stats_folder,
                                                           state_name='California',
                                                           array_year_plot=array_year_plot),
        'Texas ISP': get_state_is_change_summary_data(state_stats_folder=state_stats_folder,
                                                      state_name='Texas',
                                                      array_year_plot=array_year_plot),
        'Atlanta MSA ISP': get_msa_is_change_summary_data(msa_stats_folder=msa_stats_folder,
                                                          geoid=ATLANTA_MSA_GEOID,
                                                          array_year_plot=array_year_plot),
        'Houston MSA ISP': get_msa_is_change_summary_data(msa_stats_folder=msa_stats_folder,
                                                          geoid=HOUSTON_MSA_GEOID,
                                                          array_year_plot=array_year_plot),
    }

    for region_title, df_region_is_change_sum_plot in dict_region_is_change_sum.items():
        print()
        print(f'{region_title} adjusted IS area change stats summary:')
        print_adjust_is_area_change_stats(df_is_change_sum_conus_plot_adjust=df_region_is_change_sum_plot)

        plot_region_is_area_change(df_region_is_change_sum_plot,
                                   region_title,
                                   figsize=figsize,
                                   xlim=xlim, ylim_1=ylim_1, ylim_2=ylim_2,
                                   sns_style=sns_style,
                                   legend_flag=legend_flag,
                                   plot_flag=plot_flag,
                                   flag_highlight_2008=flag_highlight_2008,
                                   fill_alpha=0.3,
                                   )


