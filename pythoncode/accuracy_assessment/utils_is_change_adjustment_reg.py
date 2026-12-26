"""
    adjust the IS change area using all-sample regression results
"""

import numpy as np
import os
from os.path import join
import sys
import matplotlib
from matplotlib import pyplot as plt

pwd = os.getcwd()
rootpath = os.path.abspath(os.path.join(pwd, '../..'))
path_pythoncode = join(rootpath, 'pythoncode')
sys.path.append(path_pythoncode)

import statsmodels.api as sm
import geopandas as gpd
from scipy import stats

from accuracy_assessment.conus_is_pct_accuracy_unbias import get_ns_is_weight
from accuracy_assessment.conus_is_pct_accuracy import get_evaluation_sample_chips


def get_weight_regression_results():
    """

    :return:
    """

    # get the sample-based IS pct from 2010 to 2020
    array_target_year = np.arange(2010, 2021)

    sample_folder = 'v4_conus_ic_pct_2010_2020'
    sample_block_size = 9

    path_sample_folder = join(rootpath, 'results', 'accuracy_assessment', 'conus_is_pct')

    output_filename_gpkg = join(path_sample_folder, f'{sample_folder}_is_pct_sample.gpkg')
    gpd_sample = gpd.read_file(output_filename_gpkg, layer=f'{sample_folder}_sample')

    output_filename_prefix = 'conus_isp_post_processing_binary_is_ndvi015_sm'

    (img_reference_isp,
     img_annual_nlcd_isp,
     img_conus_isp) = get_evaluation_sample_chips(gpd_sample=gpd_sample,
                                                  sample_block_size=sample_block_size,
                                                  path_sample_folder=path_sample_folder,
                                                  sample_folder=sample_folder,
                                                  output_filename_prefix=output_filename_prefix)

    array_sample_conus_isp = img_conus_isp.flatten()
    array_sample_reference_isp = img_reference_isp.flatten()

    (weight_ns_mean_conus, weight_is_mean_conus) = get_ns_is_weight(array_target_year=array_target_year)

    # weighted regression between the sample and CONUS IS percentage data
    x = array_sample_conus_isp.reshape(-1, 1)
    y = array_sample_reference_isp.reshape(-1, 1)

    w = np.where(x == 0,
                 weight_ns_mean_conus,
                 weight_is_mean_conus)  # get the weight for each sample point

    w = w / np.nansum(w)  # normalize the weight

    # use statsmodels to get the regression summary, the results is the same as sklearn but can also estimate the 95% CI
    X = sm.add_constant(x)  # adding a constant to get the incercept
    model = sm.WLS(y, X, weights=w)
    results = model.fit()

    return (x, y, results)


def cal_isp_reg_confidence_interval(weight_reg_summary,
                                    x_input=np.arange(0, 101)):
    """
        get the 95% confidence interval of the weighted regression line

        :param weight_reg_summary:
        :return:
            x_reg_plot: x values for regression line plot, default is np.arange(0, 101), ISP from 0 to 100
            ci_upper: upper bound of 95% CI
            ci_lower: lower bound of 95% CI
    """

    X_pred = np.column_stack([np.ones_like(x_input), x_input])  # if you used add_constant()

    params = weight_reg_summary.params
    cov = weight_reg_summary.cov_params()

    # Predicted mean line
    y_pred = X_pred @ params

    # Standard error of predicted mean:
    se_pred = np.sqrt(np.sum(X_pred @ cov * X_pred, axis=1))

    # Get critical t value
    df = weight_reg_summary.df_resid
    alpha = 0.05
    t_crit = stats.t.ppf(1 - alpha / 2, df)

    # Confidence interval for the prediction of the *mean*
    ci_upper = y_pred + t_crit * se_pred
    ci_lower = y_pred - t_crit * se_pred

    # if the input_x is a single value, return the value instead of array
    if np.isscalar(x_input):
        y_pred = y_pred[0]
        ci_upper = ci_upper[0]
        ci_lower = ci_lower[0]

    return (x_input, y_pred, ci_upper, ci_lower)


def extract_array_of_is_changes(img_sum_isp_change_stats_diag_zero_conus_1988_2020):
    """
        extract the array of IS changes from 1988 to 2020

        :param img_sum_isp_change_stats_diag_zero_conus_1988_2020: the array recording the IS change stats from 1988 to 2020

        :return:
    """

    # expansion
    array_expansion_intensity = np.concatenate([
        np.full(int(img_sum_isp_change_stats_diag_zero_conus_1988_2020[0, p]), p)
        for p in range(1, 101)
    ])

    # reversal
    array_reversal_intensity = -np.concatenate([
        np.full(int(img_sum_isp_change_stats_diag_zero_conus_1988_2020[p, 0]), p)
        for p in range(1, 101)
    ])

    # intensification
    array_intensification_start = np.concatenate([
        np.full(int(img_sum_isp_change_stats_diag_zero_conus_1988_2020[p, q]), p)
        for p in range(1, 101) for q in range(p + 1, 101)
    ])

    array_intensification_end = np.concatenate([
        np.full(int(img_sum_isp_change_stats_diag_zero_conus_1988_2020[p, q]), q)
        for p in range(1, 101) for q in range(p + 1, 101)
    ])

    array_intensification_intensity = array_intensification_end - array_intensification_start

    # decline
    array_decline_start = np.concatenate([
        np.full(int(img_sum_isp_change_stats_diag_zero_conus_1988_2020[q, p]), q)
        for p in range(1, 101) for q in range(p + 1, 101)
    ])

    array_decline_end = np.concatenate([
        np.full(int(img_sum_isp_change_stats_diag_zero_conus_1988_2020[q, p]), p)
        for p in range(1, 101) for q in range(p + 1, 101)
    ])

    array_decline_intensity = array_decline_end - array_decline_start

    return (array_expansion_intensity, array_reversal_intensity,
            array_intensification_start, array_intensification_end, array_intensification_intensity,
            array_decline_start, array_decline_end, array_decline_intensity
            )


def generate_adjusted_conus_is_change_dataframe(df_is_change_sum_conus_plot,
                                                weight_reg_summary,
                                                img_sum_isp_change_stats_diag_zero_conus_plot):
    """
        generate the adjusted CONUS IS change dataframe based on regression results

        :param df_is_change_sum_conus_plot:
        :param weight_reg_summary:
        :param img_sum_isp_change_stats_diag_zero_conus_plot:
        :return:
    """

    # adjust the IS area and change area with uncertainty interval

    df_is_change_sum_conus_plot_adjust = df_is_change_sum_conus_plot.copy()
    df_is_change_sum_conus_plot_adjust = df_is_change_sum_conus_plot_adjust.reset_index(drop=True)

    conus_total_area = df_is_change_sum_conus_plot_adjust['total_area'].values[0]

    array_is_pct_year_1 = df_is_change_sum_conus_plot_adjust['is_area_year_1'].values / conus_total_area * 100.0
    array_is_pct_year_2 = df_is_change_sum_conus_plot_adjust['is_area_year_2'].values / conus_total_area * 100.0

    (array_is_pct_year_1,
     array_is_pct_year_1_adjust,
     ci_upper_is_pct_year_1,
     ci_lower_is_pct_year_1,) = cal_isp_reg_confidence_interval(weight_reg_summary,
                                                                x_input=array_is_pct_year_1)

    (array_is_pct_year_2,
     array_is_pct_year_2_adjust,
     ci_upper_is_pct_year_2,
     ci_lower_is_pct_year_2,) = cal_isp_reg_confidence_interval(weight_reg_summary,
                                                                x_input=array_is_pct_year_2)

    df_is_change_sum_conus_plot_adjust['is_area_year_1_adjust'] = array_is_pct_year_1_adjust / 100.0 * conus_total_area
    df_is_change_sum_conus_plot_adjust['is_area_year_2_adjust'] = array_is_pct_year_2_adjust / 100.0 * conus_total_area

    df_is_change_sum_conus_plot_adjust['is_area_year_1_ci_lower'] = ci_lower_is_pct_year_1 / 100.0 * conus_total_area
    df_is_change_sum_conus_plot_adjust['is_area_year_1_ci_upper'] = ci_upper_is_pct_year_1 / 100.0 * conus_total_area
    df_is_change_sum_conus_plot_adjust['is_area_year_2_ci_lower'] = ci_lower_is_pct_year_2 / 100.0 * conus_total_area
    df_is_change_sum_conus_plot_adjust['is_area_year_2_ci_upper'] = ci_upper_is_pct_year_2 / 100.0 * conus_total_area

    # insert columns for adjusted IS change components
    df_is_change_sum_conus_plot_adjust['area_is_expansion_adjust'] = np.nan
    df_is_change_sum_conus_plot_adjust['area_is_expansion_ci_upper'] = np.nan
    df_is_change_sum_conus_plot_adjust['area_is_expansion_ci_lower'] = np.nan

    df_is_change_sum_conus_plot_adjust['area_is_intensification_adjust'] = np.nan
    df_is_change_sum_conus_plot_adjust['area_is_intensification_ci_upper'] = np.nan
    df_is_change_sum_conus_plot_adjust['area_is_intensification_ci_lower'] = np.nan

    df_is_change_sum_conus_plot_adjust['area_is_decline_adjust'] = np.nan
    df_is_change_sum_conus_plot_adjust['area_is_decline_ci_upper'] = np.nan
    df_is_change_sum_conus_plot_adjust['area_is_decline_ci_lower'] = np.nan

    df_is_change_sum_conus_plot_adjust['area_is_reversal_adjust'] = np.nan
    df_is_change_sum_conus_plot_adjust['area_is_reversal_ci_upper'] = np.nan
    df_is_change_sum_conus_plot_adjust['area_is_reversal_ci_lower'] = np.nan

    df_is_change_sum_conus_plot_adjust['total_is_area_change_adjust'] = np.nan
    df_is_change_sum_conus_plot_adjust['total_is_area_change_ci_upper'] = np.nan
    df_is_change_sum_conus_plot_adjust['total_is_area_change_ci_lower'] = np.nan

    # adjust the year-to-year change area
    for i_year in range(0, len(df_is_change_sum_conus_plot_adjust)):
        img_sum_isp_change_stats_diag_zero_conus_single_year = img_sum_isp_change_stats_diag_zero_conus_plot[i_year, :, :]

        img_sum_isp_change_stats_diag_zero_conus_single_year[np.isnan(img_sum_isp_change_stats_diag_zero_conus_single_year)] = 0

        count_expansion = df_is_change_sum_conus_plot_adjust['count_is_expansion'].values[i_year]
        count_reversal = df_is_change_sum_conus_plot_adjust['count_is_reversal'].values[i_year]
        count_intensification = df_is_change_sum_conus_plot_adjust['count_is_intensification'].values[i_year]
        count_decline = df_is_change_sum_conus_plot_adjust['count_is_decline'].values[i_year]

        (array_expansion_intensity,
         array_reversal_intensity,  # negative values
         array_intensification_start,
         array_intensification_end,
         array_intensification_intensity,
         array_decline_start,
         array_decline_end,
         array_decline_intensity) = extract_array_of_is_changes(img_sum_isp_change_stats_diag_zero_conus_single_year)

        (expansion_start_ori,
         expansion_start_adjust,
         ci_upper_expansion_start,
         ci_lower_expansion_start,) = cal_isp_reg_confidence_interval(weight_reg_summary,
                                                                      x_input=0)

        (expansion_end_ori,
         expansion_end_adjust,
         ci_upper_expansion_end,
         ci_lower_expansion_end,) = cal_isp_reg_confidence_interval(weight_reg_summary,
                                                                    x_input=np.nanmean(array_expansion_intensity))

        (intensification_start_ori,
         intensification_start_adjust,
         ci_upper_intensification_start,
         ci_lower_intensification_start,) = cal_isp_reg_confidence_interval(weight_reg_summary,
                                                                            x_input=np.nanmean(array_intensification_start))

        (intensification_end_ori,
         intensification_end_adjust,
         ci_upper_intensification_end,
         ci_lower_intensification_end,) = cal_isp_reg_confidence_interval(weight_reg_summary,
                                                                          x_input=np.nanmean(array_intensification_end))

        (decline_start_ori,
         decline_start_adjust,
         ci_upper_decline_start,
         ci_lower_decline_start,) = cal_isp_reg_confidence_interval(weight_reg_summary,
                                                                    x_input=np.nanmean(array_decline_start))

        (decline_end_ori,
         decline_end_adjust,
         ci_upper_decline_end,
         ci_lower_decline_end,) = cal_isp_reg_confidence_interval(weight_reg_summary,
                                                                  x_input=np.nanmean(array_decline_end))

        (reversal_start_ori,
         reversal_start_adjust,
         ci_upper_reversal_start,
         ci_lower_reversal_start,) = cal_isp_reg_confidence_interval(weight_reg_summary,
                                                                     x_input=np.nanmean(np.abs(array_reversal_intensity)))

        (reversal_end_ori,
         reversal_end_adjust,
         ci_upper_reversal_end,
         ci_lower_reversal_end,) = cal_isp_reg_confidence_interval(weight_reg_summary,
                                                                   x_input=0)

        area_expansion_adjust = (expansion_end_adjust - expansion_start_adjust) * count_expansion * 900 / 100
        area_expansion_ci_upper = (ci_upper_expansion_end - ci_lower_expansion_start) * count_expansion * 900 / 100
        area_expansion_ci_lower = (ci_lower_expansion_end - ci_upper_expansion_start) * count_expansion * 900 / 100

        area_intensification_adjust = (intensification_end_adjust - intensification_start_adjust) * count_intensification * 900 / 100
        area_intensification_ci_upper = (ci_upper_intensification_end - ci_lower_intensification_start) * count_intensification * 900 / 100
        area_intensification_ci_lower = (ci_lower_intensification_end - ci_upper_intensification_start) * count_intensification * 900 / 100

        area_reversal_adjust = (reversal_end_adjust - reversal_start_adjust) * count_reversal * 900 / 100
        area_reversal_ci_upper = (ci_upper_reversal_end - ci_lower_reversal_start) * count_reversal * 900 / 100
        area_reversal_ci_lower = (ci_lower_reversal_end - ci_upper_reversal_start) * count_reversal * 900 / 100

        # convert to absolute values
        area_reversal_adjust = np.abs(area_reversal_adjust)
        area_reversal_ci_upper = np.abs(area_reversal_ci_upper)
        area_reversal_ci_lower = np.abs(area_reversal_ci_lower)

        area_decline_adjust = (decline_end_adjust - decline_start_adjust) * count_decline * 900 / 100
        area_decline_ci_upper = (ci_upper_decline_end - ci_lower_decline_start) * count_decline * 900 / 100
        area_decline_ci_lower = (ci_lower_decline_end - ci_upper_decline_start) * count_decline * 900 / 100

        # convert to absolute values
        area_decline_adjust = np.abs(area_decline_adjust)
        area_decline_ci_upper = np.abs(area_decline_ci_upper)
        area_decline_ci_lower = np.abs(area_decline_ci_lower)

        # convert to 0 if count is 0 to avoid nan results
        if count_expansion == 0:
            area_expansion_adjust = 0.0
            area_expansion_ci_upper = 0.0
            area_expansion_ci_lower = 0.0
        if count_intensification == 0:
            area_intensification_adjust = 0.0
            area_intensification_ci_upper = 0.0
            area_intensification_ci_lower = 0.0
        if count_reversal == 0:
            area_reversal_adjust = 0.0
            area_reversal_ci_upper = 0.0
            area_reversal_ci_lower = 0.0
        if count_decline == 0:
            area_decline_adjust = 0.0
            area_decline_ci_upper = 0.0
            area_decline_ci_lower = 0.0

        area_total_change_adjust = (array_is_pct_year_2_adjust[i_year] - array_is_pct_year_1_adjust[i_year]) / 100.0 * conus_total_area
        assert np.abs(area_total_change_adjust - (area_expansion_adjust + area_intensification_adjust - area_reversal_adjust - area_decline_adjust)) < 1e-3, \
            f'area change not match at year index {i_year}'

        area_total_change_ci_upper = (area_expansion_ci_upper + area_intensification_ci_upper - area_reversal_ci_upper - area_decline_ci_upper)
        area_total_change_ci_lower = (area_expansion_ci_lower + area_intensification_ci_lower - area_reversal_ci_lower - area_decline_ci_lower)

        # different from the above one, this one has narrow 95% CI
        # area_total_change_ci_upper = (ci_upper_is_pct_year_2[i_year] - ci_upper_is_pct_year_1[i_year]) / 100.0 * conus_total_area
        # area_total_change_ci_lower = (ci_lower_is_pct_year_2[i_year] - ci_lower_is_pct_year_1[i_year]) / 100.0 * conus_total_area

        # print(area_total_change)
        # print((area_expansion_adjust + area_intensification_adjust + area_reversal_adjust + area_decline_adjust))
        # print('---')

        df_is_change_sum_conus_plot_adjust.loc[i_year, 'area_is_expansion_adjust'] = area_expansion_adjust
        df_is_change_sum_conus_plot_adjust.loc[i_year, 'area_is_expansion_ci_upper'] = area_expansion_ci_upper
        df_is_change_sum_conus_plot_adjust.loc[i_year, 'area_is_expansion_ci_lower'] = area_expansion_ci_lower

        df_is_change_sum_conus_plot_adjust.loc[i_year, 'area_is_intensification_adjust'] = area_intensification_adjust
        df_is_change_sum_conus_plot_adjust.loc[i_year, 'area_is_intensification_ci_upper'] = area_intensification_ci_upper
        df_is_change_sum_conus_plot_adjust.loc[i_year, 'area_is_intensification_ci_lower'] = area_intensification_ci_lower

        df_is_change_sum_conus_plot_adjust.loc[i_year, 'area_is_decline_adjust'] = area_decline_adjust
        df_is_change_sum_conus_plot_adjust.loc[i_year, 'area_is_decline_ci_upper'] = area_decline_ci_upper
        df_is_change_sum_conus_plot_adjust.loc[i_year, 'area_is_decline_ci_lower'] = area_decline_ci_lower

        df_is_change_sum_conus_plot_adjust.loc[i_year, 'area_is_reversal_adjust'] = area_reversal_adjust
        df_is_change_sum_conus_plot_adjust.loc[i_year, 'area_is_reversal_ci_upper'] = area_reversal_ci_upper
        df_is_change_sum_conus_plot_adjust.loc[i_year, 'area_is_reversal_ci_lower'] = area_reversal_ci_lower

        df_is_change_sum_conus_plot_adjust.loc[i_year, 'total_is_area_change_adjust'] = area_total_change_adjust
        df_is_change_sum_conus_plot_adjust.loc[i_year, 'total_is_area_change_ci_upper'] = area_total_change_ci_upper
        df_is_change_sum_conus_plot_adjust.loc[i_year, 'total_is_area_change_ci_lower'] = area_total_change_ci_lower

    return df_is_change_sum_conus_plot_adjust


def plot_reg_confidence_interval(x, y,
                                 x_reg_plot,
                                 y_reg,
                                 ci_upper,
                                 ci_lower,
                                 flag_1_to_1=True,
                                 xlim=(-1, 101),
                                 ylim=(-1, 101),
                                 figsize=(12, 10),
                                 x_label='Reference %ISA',
                                 y_label='Mapped %ISA',
                                 gridsize=50,
                                 bins='log',
                                 cbar_label='Count',
                                 title=None,
                                 ):
    """
        plot the hexbin density of reference (x-axis) vs mapped (y-axis) values,
        together with the weighted regression line and its 95% CI

        :param x: mapped %ISA values (plotted on the y-axis)
        :param y: reference %ISA values (plotted on the x-axis)
        :param x_reg_plot: predictor (%ISP) values used to generate the regression line,
                           plotted on the y-axis
        :param y_reg: predicted reference %ISA values, plotted on the x-axis
        :param ci_upper: upper bound of the 95% CI of the predicted reference %ISA
        :param ci_lower: lower bound of the 95% CI of the predicted reference %ISA
    """

    matplotlib.rcParams['font.family'] = "Arial"

    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=figsize)
    tick_label_size = 28
    axis_label_size = 30
    cbar_tick_label_size = 24
    title_label_size = 32
    tick_length = 4

    cmap = matplotlib.colormaps.get_cmap('Spectral_r')
    # grids containing at least one point will be displayed
    img = ax.hexbin(y, x, gridsize=gridsize, cmap=cmap, bins=bins, mincnt=1)

    # mean location: reference on x-axis, mapped on y-axis
    ax.scatter(np.mean(y), np.mean(x), marker='s', s=180,
               facecolors='yellow', edgecolors='black', linewidths=2,
               zorder=5, label='Mean')
    ax.scatter(np.mean(y), np.mean(x), marker='P', s=90,
               color='black', zorder=6)

    if flag_1_to_1 == True:
        ax.plot([xlim[0], xlim[1]], [ylim[0], ylim[1]],
                color='#363737', linestyle='--', linewidth=3.3,
                label='1:1 line')

    # regression line: predicted reference %ISA on x-axis, predictor on y-axis
    ax.plot(y_reg, x_reg_plot, color='red',
            linestyle='solid', linewidth=3.5,
            label='Weighted regression line')

    # Confidence band
    ax.fill_betweenx(x_reg_plot, ci_lower, ci_upper,
                     color='red',
                     alpha=0.4,
                     label="95% CI")

    # Adding colorbar
    cb = fig.colorbar(img, ax=ax, cmap=cmap)
    cb.ax.tick_params(labelsize=cbar_tick_label_size)
    cb.ax.set_ylabel(cbar_label, size=axis_label_size)

    ax.tick_params('x', labelsize=tick_label_size, direction='out',
                   length=tick_length, bottom=True)
    ax.tick_params('y', labelsize=tick_label_size, direction='out',
                   length=tick_length, left=True)

    ax.set_xlabel(x_label, size=axis_label_size)
    ax.set_ylabel(y_label, size=axis_label_size)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    ax.set_title(title, size=title_label_size)

    ax.legend(fontsize=20, loc='best', frameon=False)

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':

    (x, y, results) = get_weight_regression_results()

    (x_reg_plot,
     y_reg,
     ci_lower,
     ci_upper) = cal_isp_reg_confidence_interval(results,
                                                 x_input=np.arange(0, 101))

    intercept, slope = results.params
    print(f'intercept: {intercept}, slope: {slope}')

    # plot the scatter plot with weighted regression line
    plot_reg_confidence_interval(x, y,
                                 x_reg_plot,
                                 y_reg,
                                 ci_upper,
                                 ci_lower,
                                 flag_1_to_1=True,
                                 xlim=(-1, 101),
                                 ylim=(-1, 101),
                                 figsize=(12, 10),
                                 x_label='Reference %ISA',
                                 y_label='Mapped %ISA',
                                 gridsize=50,
                                 bins='log',
                                 cbar_label='Count',
                                 title=None,
                                 )








