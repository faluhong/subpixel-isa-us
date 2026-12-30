"""
    calculate the uncertainty of CONUS %ISA estimation accuracy by stratified bootstrapping

    Sample design: 30 sample blocks in the "ISP = 0" stratum and 20 sample blocks in the
    "ISP > 0" stratum (50 sample blocks in total).

    For each bootstrap replicate, 30 blocks are drawn with replacement from the "ISP = 0"
    stratum and 20 blocks are drawn with replacement from the "ISP > 0" stratum, so that
    the stratified sample design is preserved. The area-weighted accuracy (Bias, MAE, RMSE)
    and the weighted mean mapped/reference %ISA are recalculated for each replicate, and
    the 2.5th and 97.5th percentiles of the replicate statistics give the 95% confidence
    interval.
"""

import numpy as np
import pandas as pd
import os
from os.path import join, exists
import sys
import matplotlib.pyplot as plt
import seaborn as sns

pwd = os.getcwd()
rootpath = os.path.abspath(os.path.join(pwd, '../..'))
path_pythoncode = os.path.join(rootpath, 'pythoncode')
sys.path.append(rootpath)
sys.path.append(path_pythoncode)


from accuracy_assessment.conus_is_pct_accuracy_unbias import (get_ns_is_weight,
                                                               prepare_evaluation_ard_data)


def calculate_stratified_weighted_accuracy(array_mapped_isp, array_reference_isp,
                                           mask_stratum_ns,
                                           weight_ns_mean, weight_is_mean):
    """
        calculate the area-weighted accuracy of %ISA from the stratified sample

        The error statistics (Bias, MAE, RMSE) and the mean mapped/reference %ISA are first
        calculated within the "ISP = 0" stratum (mask_stratum_ns) and the "ISP > 0" stratum
        (~mask_stratum_ns) separately, and then combined with the CONUS-level area weights
        of the natural-surface (weight_ns_mean) and impervious-surface (weight_is_mean)
        strata, following calculate_unbias_accuracy.

        :param array_mapped_isp: mapped %ISA of the evaluated dataset (CONUS IS or Annual NLCD)
        :param array_reference_isp: reference %ISA
        :param mask_stratum_ns: boolean mask of the sample blocks in the "ISP = 0" stratum
        :param weight_ns_mean: area weight of the "ISP = 0" stratum
        :param weight_is_mean: area weight of the "ISP > 0" stratum
        :return: dict of the weighted statistics
    """

    difference_isp = array_mapped_isp - array_reference_isp
    mask_stratum_is = ~mask_stratum_ns

    stats_ns = {'bias': np.nanmean(difference_isp[mask_stratum_ns]),
                'mae': np.nanmean(np.abs(difference_isp[mask_stratum_ns])),
                'rmse': np.sqrt(np.nanmean(np.square(difference_isp[mask_stratum_ns]))),
                'mapped': np.nanmean(array_mapped_isp[mask_stratum_ns]),
                'reference': np.nanmean(array_reference_isp[mask_stratum_ns])}

    stats_is = {'bias': np.nanmean(difference_isp[mask_stratum_is]),
                'mae': np.nanmean(np.abs(difference_isp[mask_stratum_is])),
                'rmse': np.sqrt(np.nanmean(np.square(difference_isp[mask_stratum_is]))),
                'mapped': np.nanmean(array_mapped_isp[mask_stratum_is]),
                'reference': np.nanmean(array_reference_isp[mask_stratum_is])}

    bias_weight = weight_ns_mean * stats_ns['bias'] + weight_is_mean * stats_is['bias']
    mae_weight = weight_ns_mean * stats_ns['mae'] + weight_is_mean * stats_is['mae']
    rmse_weight = np.sqrt(weight_ns_mean * stats_ns['rmse'] ** 2
                          + weight_is_mean * stats_is['rmse'] ** 2)
    weighted_mapped = weight_ns_mean * stats_ns['mapped'] + weight_is_mean * stats_is['mapped']
    weighted_reference = weight_ns_mean * stats_ns['reference'] + weight_is_mean * stats_is['reference']

    return {'bias_weight': bias_weight,
            'mae_weight': mae_weight,
            'rmse_weight': rmse_weight,
            'weighted_mapped': weighted_mapped,
            'weighted_reference': weighted_reference}


def bootstrapping_stratified(bootstrapping_times,
                             array_mapped_isp, array_reference_isp,
                             mask_stratum_ns,
                             weight_ns_mean, weight_is_mean,
                             random_seed=42):
    """
        stratified nonparametric bootstrapping of the area-weighted %ISA accuracy

        In each of the bootstrapping rounds, sample blocks are drawn with replacement within
        each stratum (30 blocks from the "ISP = 0" stratum and 20 blocks from the
        "ISP > 0" stratum), and the weighted accuracy is recalculated.

        :param bootstrapping_times: number of bootstrap replicates
        :param array_mapped_isp: mapped %ISA of the evaluated dataset (CONUS IS or Annual NLCD)
        :param array_reference_isp: reference %ISA
        :param mask_stratum_ns: boolean mask of the sample blocks in the "ISP = 0" stratum
        :param weight_ns_mean: area weight of the "ISP = 0" stratum
        :param weight_is_mean: area weight of the "ISP > 0" stratum
        :param random_seed: random seed for reproducibility
        :return: DataFrame with the bootstrapping statistics
    """

    rng = np.random.default_rng(random_seed)

    index_stratum_ns = np.flatnonzero(mask_stratum_ns)
    index_stratum_is = np.flatnonzero(~mask_stratum_ns)
    number_ns = len(index_stratum_ns)
    number_is = len(index_stratum_is)

    # the resampled blocks are ordered as [ISP = 0 stratum, ISP > 0 stratum]
    mask_ns_resample = np.zeros(number_ns + number_is, dtype=bool)
    mask_ns_resample[:number_ns] = True

    columns = ['bootstrapping_id', 'index_select',
               'bias_weight', 'mae_weight', 'rmse_weight',
               'mean mapped %ISA', 'mean reference %ISA',
               'weighted mapped %ISA', 'weighted reference %ISA',
               'relative bias', 'relative MAE']

    records = []
    for i_bootstrapping in range(0, bootstrapping_times):
        index_select_ns = rng.choice(index_stratum_ns, size=number_ns, replace=True)
        index_select_is = rng.choice(index_stratum_is, size=number_is, replace=True)
        index_select = np.concatenate((index_select_ns, index_select_is))
        index_select_text = np.array2string(index_select, max_line_width=10 ** 6)

        array_mapped_select = array_mapped_isp[index_select]
        array_reference_select = array_reference_isp[index_select]

        stats_select = calculate_stratified_weighted_accuracy(array_mapped_select,
                                                              array_reference_select,
                                                              mask_ns_resample,
                                                              weight_ns_mean,
                                                              weight_is_mean)

        mean_mapped = np.nanmean(array_mapped_select)
        mean_reference = np.nanmean(array_reference_select)
        relative_bias = stats_select['bias_weight'] / stats_select['weighted_reference'] * 100
        relative_mae = stats_select['mae_weight'] / stats_select['weighted_reference'] * 100

        records.append([i_bootstrapping + 1, index_select_text,
                        stats_select['bias_weight'], stats_select['mae_weight'],
                        stats_select['rmse_weight'],
                        mean_mapped, mean_reference,
                        stats_select['weighted_mapped'], stats_select['weighted_reference'],
                        relative_bias, relative_mae])

        if (i_bootstrapping + 1) % 1000 == 0:
            print(f'  bootstrapping iteration {i_bootstrapping + 1}/{bootstrapping_times}')

    df_bootstrapping_accuracy = pd.DataFrame(records, columns=columns)
    return df_bootstrapping_accuracy


def hist_plot_stats(data_plot,
                    title=None,
                    x_label='',
                    y_label='',
                    bins='auto',
                    binrange=None,
                    kde=False,
                    stats='count',
                    figsize=(14, 8),
                    discrete=False,
                    xlim=None,
                    x_ticks_rotation=0,
                    tick_label_size=18,
                    sns_style="whitegrid",
                    color='#75bbfd'):
    """
        histogram plot the stats of the data
    """

    sns.set_style(sns_style)

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=figsize)
    legend_size = 20
    tick_label_size = tick_label_size
    axis_label_size = 24
    title_label_size = 28
    tick_length = 4

    ax.tick_params('x', labelsize=tick_label_size, direction='out', length=tick_length, bottom=True, which='major')
    ax.tick_params('y', labelsize=tick_label_size, direction='out', length=tick_length, left=True, which='major')

    ax.set_xlabel(x_label, size=axis_label_size)
    ax.set_ylabel(y_label, size=axis_label_size)

    ax = sns.histplot(data=data_plot,
                      stat=stats,
                      bins=bins,
                      kde=kde,
                      binrange=binrange,
                      discrete=discrete,
                      alpha=1.0,
                      color=color,
                      )

    ax.set_title(title, size=title_label_size)
    plt.xlim(xlim)
    plt.xticks(rotation=x_ticks_rotation)

    plt.tight_layout()
    plt.show()


def print_table_s7(dict_point_estimate, dict_df_bootstrap):
    """
        print Table S7: area-adjusted (stratified) estimates of the mean reference %ISA,
        mean mapped %ISA and the accuracy statistics, with the 95% confidence intervals
        (2.5th and 97.5th percentiles) from the bootstrap replicates.

        :param dict_point_estimate: dict of the full-sample (point) estimates of each dataset
        :param dict_df_bootstrap: dict of the bootstrapping DataFrame of each dataset
        :return: summary DataFrame of Table S7
    """

    def estimate_ci(point_value, df_bootstrap, column_name, decimals):
        value_95 = np.percentile(df_bootstrap[column_name], [2.5, 97.5])
        return f'{point_value:.{decimals}f} [{value_95[0]:.{decimals}f}, {value_95[1]:.{decimals}f}]'

    dataset_label = {'conus_isp': 'CONUS %ISA', 'annual_nlcd': 'Annual NLCD %ISA'}
    rows = []
    for dataset_name in ['conus_isp', 'annual_nlcd']:
        point = dict_point_estimate[dataset_name]
        df_bootstrap = dict_df_bootstrap[dataset_name]
        relative_bias_point = point['bias_weight'] / point['weighted_reference'] * 100
        relative_mae_point = point['mae_weight'] / point['weighted_reference'] * 100

        rows.append({'Data': dataset_label[dataset_name],
                     'Mean reference %ISA': estimate_ci(point['weighted_reference'], df_bootstrap,
                                                        'weighted reference %ISA', 2),
                     'Mean mapped %ISA': estimate_ci(point['weighted_mapped'], df_bootstrap,
                                                     'weighted mapped %ISA', 2),
                     'Bias (%)': estimate_ci(point['bias_weight'], df_bootstrap, 'bias_weight', 2),
                     'Relative bias (%)': estimate_ci(relative_bias_point, df_bootstrap, 'relative bias', 0),
                     'MAE (%)': estimate_ci(point['mae_weight'], df_bootstrap, 'mae_weight', 2),
                     'Relative MAE (%)': estimate_ci(relative_mae_point, df_bootstrap, 'relative MAE', 0),
                     'RMSE (%)': estimate_ci(point['rmse_weight'], df_bootstrap, 'rmse_weight', 2)})

    df_table_s7 = pd.DataFrame(rows, columns=['Data', 'Mean reference %ISA', 'Mean mapped %ISA',
                                              'Bias (%)', 'Relative bias (%)', 'MAE (%)',
                                              'Relative MAE (%)', 'RMSE (%)'])

    print('\nTable S7. Area-adjusted (stratified) estimates of the mean and accuracy of percent impervious')
    print('surface area (%ISA) for the CONUS %ISA and Annual NLCD %ISA products, based on the central pixel')
    print('of the 50 sample blocks during 2010 and 2020. Numbers in brackets give 95% confidence intervals')
    print('from 10,000 bootstrap replicates. Bias is mapped minus reference. Relative bias and relative MAE')
    print('are expressed as percentages of the mean reference %ISA. MAE and RMSE denote mean absolute error')
    print('and root mean square error. Both products are evaluated against the same stratified sample.')
    print(df_table_s7.to_string(index=False))
    return df_table_s7


# def main():
if __name__ == '__main__':

    sample_folder = 'v4_conus_ic_pct_2010_2020'
    sample_block_size = 9

    output_filename_prefix = 'conus_isp_post_processing_binary_is_ndvi015_sm'

    (array_reference_isp_sum,
     array_annual_nlcd_isp_sum,
     array_conus_isp_sum) = prepare_evaluation_ard_data(sample_folder=sample_folder,
                                                        sample_block_size=sample_block_size,
                                                        array_resolution=np.array([30, 90, 150, 210, 270]),
                                                        output_filename_prefix=output_filename_prefix)

    # get the evaluation sample data at 30-meter resolution
    array_reference_isp = array_reference_isp_sum[0, :]
    array_annual_nlcd_isp = array_annual_nlcd_isp_sum[0, :]
    array_conus_isp = array_conus_isp_sum[0, :]

    # get the weight of different stratum
    array_target_year = np.arange(2010, 2021)

    (weight_ns_mean, weight_is_mean) = get_ns_is_weight(array_target_year=array_target_year)

    # the strata of the sample design: "ISP = 0" stratum (30 blocks) and "ISP > 0" stratum (20 blocks)
    mask_stratum_ns = array_conus_isp == 0
    assert mask_stratum_ns.sum() == 30 and (~mask_stratum_ns).sum() == 20, \
        'Expected 30 sample blocks in the "ISP = 0" stratum and 20 in the "ISP > 0" stratum'

    # full-sample (point) estimates
    result_conus_isp = calculate_stratified_weighted_accuracy(array_conus_isp, array_reference_isp,
                                                              mask_stratum_ns,
                                                              weight_ns_mean, weight_is_mean)
    result_annual_nlcd = calculate_stratified_weighted_accuracy(array_annual_nlcd_isp, array_reference_isp,
                                                                mask_stratum_ns,
                                                                weight_ns_mean, weight_is_mean)

    print('CONUS IS full-sample: bias_weight={:.6f}, mae_weight={:.6f}, rmse_weight={:.6f}'.format(
        result_conus_isp['bias_weight'], result_conus_isp['mae_weight'], result_conus_isp['rmse_weight']))
    print('Annual NLCD full-sample: bias_weight={:.6f}, mae_weight={:.6f}, rmse_weight={:.6f}'.format(
        result_annual_nlcd['bias_weight'], result_annual_nlcd['mae_weight'], result_annual_nlcd['rmse_weight']))

    # stratified bootstrapping
    bootstrapping_times = 10000
    random_seed = 42

    output_folder = join(rootpath, 'results', 'accuracy_assessment', 'conus_is_pct',
                         'conus_isp_bootstrapping_results')
    if not exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)

    dict_point_estimate = {'conus_isp': result_conus_isp, 'annual_nlcd': result_annual_nlcd}
    dict_df_bootstrap = {}

    dataset_list = [('conus_isp', array_conus_isp, 'conus_isp_bootstrapping_10000.csv'),
                    ('annual_nlcd', array_annual_nlcd_isp, 'annual_nlcd_bootstrapping_10000.csv')]

    for dataset_name, array_mapped_isp, output_csv in dataset_list:

        print(f'\nStratified bootstrapping for {dataset_name} ({bootstrapping_times} replicates)...')
        df_bootstrapping = bootstrapping_stratified(bootstrapping_times=bootstrapping_times,
                                                    array_mapped_isp=array_mapped_isp,
                                                    array_reference_isp=array_reference_isp,
                                                    mask_stratum_ns=mask_stratum_ns,
                                                    weight_ns_mean=weight_ns_mean,
                                                    weight_is_mean=weight_is_mean,
                                                    random_seed=random_seed)

        output_filename = join(output_folder, output_csv)
        df_bootstrapping.to_csv(output_filename, index=False)
        dict_df_bootstrap[dataset_name] = df_bootstrapping
        print(f'bootstrapping results saved to: {output_filename}')

        # # 95% confidence interval (2.5th and 97.5th percentiles)
        # for column_stat, label_stat in [('weighted reference %ISA', 'mean reference %ISA'),
        #                                 ('weighted mapped %ISA', 'mean mapped %ISA'),
        #                                 ('bias_weight', 'bias'),
        #                                 ('mae_weight', 'mae'),
        #                                 ('rmse_weight', 'rmse')]:
        #     stats_95 = np.percentile(df_bootstrapping[column_stat], [2.5, 97.5])
        #     print('{} {} 95% CI: [{:.3f}, {:.3f}], bootstrap mean: {:.3f}'.format(
        #         dataset_name, label_stat, stats_95[0], stats_95[1], df_bootstrapping[column_stat].mean()))
        #
        # # plot the bootstrap distributions
        # for column_stat, label_stat in [('bias_weight', 'Bias'),
        #                                 ('mae_weight', 'MAE'),
        #                                 ('rmse_weight', 'RMSE')]:
        #     stats_95 = np.percentile(df_bootstrapping[column_stat], [2.5, 97.5])
        #     hist_plot_stats(df_bootstrapping[column_stat].values,
        #                     title=f'{bootstrapping_times} stratified bootstrapping {dataset_name} ' +
        #                           f'{label_stat} 95% CI [{stats_95[0]:.2f}, {stats_95[1]:.2f}]',
        #                     x_label=label_stat)

    # summary table (Table S7)
    print_table_s7(dict_point_estimate, dict_df_bootstrap)
