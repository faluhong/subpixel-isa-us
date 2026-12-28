"""
    plot the annual centroid movement distance for different targets (CONUS, states) in the manuscript

    The centroid movement distance includes IS and population centroid.
    All inputs are read from the code_for_publication repository:
        - population centroid: data/census/population_center
        - IS centroid:         results/is_centroid
"""

import os
from os.path import join

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.ticker as plticker
import matplotlib.ticker as ticker
from geopy.distance import geodesic

# use Arial for all text in the figures
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.unicode_minus'] = False

pwd = os.path.dirname(os.path.abspath(__file__))
rootpath = os.path.abspath(os.path.join(pwd, '..', '..'))

data_flag = 'conus_isp'
isp_folder = 'individual_year_tile_post_processing_binary_is_ndvi015_sm'

POP_CONUS_FILE = join(rootpath, 'data', 'census', 'population_center',
                      'conus_population_centroid', 'conus_population_centroid_annual_manual.shp')
POP_STATE_FILE = join(rootpath, 'data', 'census', 'population_center',
                      'state_population_centroid', 'state_population_centroid_annual_manual.shp')


def compute_annual_move_distance(df_sorted):
    """Compute geodesic distance (m) between consecutive annual centroid locations."""
    array_latitude = df_sorted['latitude'].values.astype(float)
    array_longitude = df_sorted['longitude'].values.astype(float)
    n = len(array_latitude)
    return np.array([
        geodesic((array_latitude[i], array_longitude[i]),
                 (array_latitude[i + 1], array_longitude[i + 1])).meters
        for i in range(n - 1)
    ], dtype=float)


def read_centroid_movement_distance_gpkg(modify_target,
                                         data_flag='conus_isp',
                                         isp_folder=isp_folder):
    """
        read the IS centroid gpkg and compute the annual centroid movement distance (in meters)

        :param modify_target: 'state' or 'conus'
        :param data_flag: data flag, e.g., 'conus_isp'
        :param isp_folder: isp folder name

        :return: numpy array of annual centroid movement distance in meters
                 - 'conus': shape (num_years,)
                 - 'state': shape (num_targets, num_years)
                 The distance for year Y is the movement from Y-1 to Y (Y = 1989 ... 2020).
    """
    output_folder = join(rootpath, 'results', 'is_centroid',
                         f'{modify_target}_level', data_flag, isp_folder)

    if modify_target == 'conus':
        gpd_centroid = gpd.read_file(join(output_folder, 'conus_centroid.gpkg'))
    elif modify_target == 'state':
        gpd_centroid = gpd.read_file(join(output_folder,
                                          f'conus_is_centroid_all_{modify_target}.gpkg'))
    else:
        raise ValueError(f"modify_target must be 'conus' or 'state', got {modify_target}")

    gpd_centroid['year'] = gpd_centroid['year'].astype(int)

    if modify_target == 'conus':
        gpd_centroid = gpd_centroid.sort_values('year').reset_index(drop=True)
        array_annual_distance_m = compute_annual_move_distance(gpd_centroid)
    else:
        list_distance = []
        for target_name, gpd_target in gpd_centroid.groupby('NAME', sort=True):
            gpd_target = gpd_target.sort_values('year').reset_index(drop=True)
            if len(gpd_target) < 2:
                continue
            list_distance.append(compute_annual_move_distance(gpd_target))
        array_annual_distance_m = np.array(list_distance)

    return array_annual_distance_m


def read_pop_centroid_movement_distance(modify_target,
                                        year_range=np.arange(1989, 2021, 1)):
    """
        read the annual population centroid shapefiles and compute the annual movement distance (in meters)

        :param modify_target: 'conus' or 'state'
        :param year_range: years to align the returned arrays to, default 1989-2020
                           (distance labelled by the end year of each consecutive pair)

        :return: array_annual_distance_m:
                 - for 'conus': numpy array of shape (num_years,) in meters
                 - for 'state': numpy array of shape (num_states, num_years) in meters
    """
    if modify_target == 'conus':
        pop_conus = gpd.read_file(POP_CONUS_FILE)
        pop_conus['year'] = pop_conus['year'].astype(int)
        pop_conus = pop_conus.sort_values('year').reset_index(drop=True)
        years = pop_conus['year'].values
        distance = pd.Series(compute_annual_move_distance(pop_conus), index=years[1:])
        array_annual_distance_m = distance.reindex(year_range).values

    elif modify_target == 'state':
        state_pop = gpd.read_file(POP_STATE_FILE)
        state_pop['year'] = state_pop['year'].astype(int)

        list_distance = []
        for state_name, state_target in state_pop.groupby('name', sort=True):
            state_target = state_target.sort_values('year').reset_index(drop=True)
            if len(state_target) < 2:
                continue
            years = state_target['year'].values
            list_distance.append(pd.Series(compute_annual_move_distance(state_target),
                                           index=years[1:]).reindex(year_range).values)
        array_annual_distance_m = np.array(list_distance)

    else:
        raise ValueError(f"modify_target must be 'conus' or 'state', got {modify_target}")

    return array_annual_distance_m


def manuscript_plot_annual_centroid_movement_distance(modify_target,
                                                      array_centroid_annual_distance_m,
                                                      array_pop_centroid_annual_distance_m=None,
                                                      array_year_plot=np.arange(1989, 2021, 1),
                                                      x_axis_interval=2,
                                                      y_axis_interval=None,
                                                      xlim=None,
                                                      ylim=None,
                                                      x_label='Year',
                                                      y_label='Centroid movement distance (m)',
                                                      ax_plot=None,
                                                      figsize=(16, 12)):
    """
        plot the annual centroid movement distance for different targets (CONUS, states) in the manuscript.
        When array_pop_centroid_annual_distance_m is provided (CONUS and state level), the population centroid
        movement distance is plotted together with the IS centroid on the same axes:
            - IS centroid: blue line + round ('o') marker
            - Population centroid: orange line + square ('s') marker
    """
    if ax_plot is None:
        fig, axes = plt.subplots(ncols=1, nrows=1, figsize=figsize)
    else:
        axes = ax_plot
        fig = axes.figure

    legend_size = 24
    tick_label_size = 28
    axis_label_size = 30
    tick_length = 4

    linestyle = 'solid'
    line_width = 3.5
    marker_size = 12

    color_is = '#1f77b4'      # blue: IS centroid
    color_pop = '#ff7f0e'     # orange: population centroid

    for axis in ['top', 'bottom', 'left', 'right']:
        axes.spines[axis].set_linewidth(2.5)

    has_population = array_pop_centroid_annual_distance_m is not None

    # plot the 2008 vertical line
    axes.axvline(x=2008, color='black', linestyle='--', linewidth=3.0)

    if modify_target == 'conus':
        # plot for CONUS with a single line for each centroid
        axes.plot(array_year_plot,
                  array_centroid_annual_distance_m,
                  color=color_is,
                  marker='o',
                  markersize=marker_size,
                  linestyle=linestyle,
                  linewidth=line_width,
                  label='IS centroid')

        if has_population:
            axes.plot(array_year_plot,
                      array_pop_centroid_annual_distance_m,
                      color=color_pop,
                      marker='s',
                      markersize=marker_size,
                      linestyle=linestyle,
                      linewidth=line_width,
                      label='Population centroid')

    else:
        # plot the mean values for all targets, together with the 95% confidence interval (standard error)
        is_mean = np.nanmean(array_centroid_annual_distance_m, axis=0)
        is_se = (1.96 * np.nanstd(array_centroid_annual_distance_m, axis=0) /
                 np.sqrt(array_centroid_annual_distance_m.shape[0]))

        axes.plot(array_year_plot, is_mean,
                  color=color_is,
                  marker='o',
                  markersize=marker_size,
                  linestyle=linestyle,
                  linewidth=line_width,
                  label='IS centroid')
        axes.fill_between(array_year_plot, is_mean + is_se, is_mean - is_se,
                          color=color_is, alpha=0.25)

        if has_population:
            pop_mean = np.nanmean(array_pop_centroid_annual_distance_m, axis=0)
            pop_se = (1.96 * np.nanstd(array_pop_centroid_annual_distance_m, axis=0) /
                      np.sqrt(array_pop_centroid_annual_distance_m.shape[0]))

            axes.plot(array_year_plot, pop_mean,
                      color=color_pop,
                      marker='s',
                      markersize=marker_size,
                      linestyle=linestyle,
                      linewidth=line_width,
                      label='Population centroid')
            axes.fill_between(array_year_plot, pop_mean + pop_se, pop_mean - pop_se,
                              color=color_pop, alpha=0.25)

    # add legend distinguishing the IS and population centroids
    axes.legend(fontsize=legend_size, frameon=False)

    axes.tick_params('x', labelsize=tick_label_size, direction='out', length=tick_length, bottom=True, which='major')
    axes.tick_params('y', labelsize=tick_label_size, direction='out', length=tick_length, left=True, which='major')

    if x_axis_interval is not None:
        axes.xaxis.set_major_locator(plticker.MultipleLocator(base=x_axis_interval))
    if y_axis_interval is not None:
        axes.yaxis.set_major_locator(plticker.MultipleLocator(base=y_axis_interval))

    # Create a FuncFormatter to change the four-digit year to two-digit year
    axes.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{int(x) % 100:02d}'))
    axes.ticklabel_format(style='plain', axis='y', useOffset=False)  # disable scientific notation

    axes.set_xlabel(x_label, size=axis_label_size)
    if y_label:
        axes.set_ylabel(y_label, size=axis_label_size)

    if xlim is not None:
        axes.set_xlim(xlim)
    if ylim is not None:
        axes.set_ylim(ylim)

    plt.tight_layout()

    if ax_plot is None:
        plt.show()


# def main():
if __name__ == '__main__':

    array_year_plot = np.arange(1989, 2021, 1)

    array_annual_distance_m_state = read_centroid_movement_distance_gpkg(modify_target='state',
                                                                         data_flag=data_flag,
                                                                         isp_folder=isp_folder)

    array_annual_distance_m_conus = read_centroid_movement_distance_gpkg(modify_target='conus',
                                                                        data_flag=data_flag,
                                                                        isp_folder=isp_folder)

    array_annual_distance_m_pop_conus = read_pop_centroid_movement_distance(modify_target='conus')
    array_annual_distance_m_pop_state = read_pop_centroid_movement_distance(modify_target='state')

    ##
    figsize = (11, 10)

    manuscript_plot_annual_centroid_movement_distance(modify_target='conus',
                                                      array_centroid_annual_distance_m=array_annual_distance_m_conus,
                                                      array_pop_centroid_annual_distance_m=array_annual_distance_m_pop_conus,
                                                      array_year_plot=array_year_plot,
                                                      ylim=(0, 9000),
                                                      figsize=figsize)

    manuscript_plot_annual_centroid_movement_distance(modify_target='state',
                                                      array_centroid_annual_distance_m=array_annual_distance_m_state,
                                                      array_pop_centroid_annual_distance_m=array_annual_distance_m_pop_state,
                                                      array_year_plot=array_year_plot,
                                                      ylim=(0, 1400),
                                                      figsize=figsize,
                                                      y_label='')
