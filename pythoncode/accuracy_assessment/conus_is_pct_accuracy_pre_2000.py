"""Evaluate CONUS ISP and Annual NLCD ISP for the 1990-2000 sample period.

The sample table and geometry use the ``v1_conus_is_pct_1990_2000`` prefix,
while digitized reference chips use ``v2_conus_is_pct_1990_2000``. Sample years
are 1990-1999 inclusive; 2000 is deliberately excluded by the sampling script.

This script reuses the accuracy functions from ``accuracy_assessment`` and:
(1) reports accuracy at 30, 90, 150, 210, and 270 m;
(2) reports pixel-level accuracy for every sample and all samples;
(3) plots validation scatterplots for CONUS ISP and Annual NLCD ISP;
(4) calculates area-adjusted accuracy for both products at the central pixel;
(5) reports nested-window and fixed-support accuracy at multiple resolutions.
"""

import os
import sys
from os.path import abspath, dirname, join

import geopandas as gpd
import numpy as np
import pandas as pd


SCRIPT_DIR = dirname(abspath(__file__))
ROOTPATH = abspath(join(SCRIPT_DIR, '..', '..'))
PATH_PYTHONCODE = join(ROOTPATH, 'pythoncode')
for _path in (ROOTPATH, PATH_PYTHONCODE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# The reference modules derive their project root from os.getcwd() at import
# time. Set it only during import so their helper functions work from any cwd.
_original_cwd = os.getcwd()
os.chdir(SCRIPT_DIR)
try:
    from pythoncode.util_function.Error_statistical import Error_statistical
    from accuracy_assessment.conus_is_pct_accuracy import (
        get_accuracy_report_different_resolution,
        get_accuracy_report_sample,
        get_evaluation_sample_chips,
        plot_validation_scatterplot,
    )
    from accuracy_assessment.conus_is_pct_accuracy_unbias import (
        calculate_unbias_accuracy,
        get_ns_is_weight,
    )
finally:
    os.chdir(_original_cwd)


SAMPLE_METADATA_PREFIX = 'v1_conus_is_pct_1990_2000'
# Prefix shared by the reference chip files under ``sample_processing``.
SAMPLE_CHIP_PREFIX = 'v2_conus_is_pct_1990_2000'
SAMPLE_BLOCK_SIZE = 9
SAMPLE_BLOCK_RADIUS = SAMPLE_BLOCK_SIZE // 2
ARRAY_RESOLUTION = np.array([30, 90, 150, 210, 270])
ARRAY_TARGET_YEAR = np.arange(1990, 2000)  # 1990-1999; 2000 is not sampled.

OUTPUT_FILENAME_PREFIX = 'conus_isp_post_processing_binary_is_ndvi015_sm'
PATH_SAMPLE_FOLDER = join(
    ROOTPATH, 'results', 'accuracy_assessment', 'conus_is_pct_pre_2000',
)


def load_evaluation_sample_chips():
    """Load sample metadata and the reference/CONUS/Annual NLCD ISP chips."""
    filename_gpkg = join(
        PATH_SAMPLE_FOLDER, f'{SAMPLE_METADATA_PREFIX}_is_pct_sample.gpkg',
    )
    gpd_sample = gpd.read_file(
        filename_gpkg, layer=f'{SAMPLE_METADATA_PREFIX}_sample',
    )

    if len(gpd_sample) == 0:
        raise ValueError('No evaluation samples were found in the sample GPKG.')
    if not gpd_sample['year'].between(1990, 1999).all():
        raise ValueError('Pre-2000 ISP evaluation only supports sample years 1990-1999.')

    img_reference_isp, img_annual_nlcd_isp, img_conus_isp = get_evaluation_sample_chips(
        gpd_sample=gpd_sample,
        sample_block_size=SAMPLE_BLOCK_SIZE,
        path_sample_folder=PATH_SAMPLE_FOLDER,
        sample_folder=SAMPLE_CHIP_PREFIX,
        output_filename_prefix=OUTPUT_FILENAME_PREFIX,
    )

    # Byte rasters use 255 as fill. Keep valid ISP values (0-100) only so fill
    # values are excluded by Error_statistical rather than treated as 255% ISP.
    for img_isp in (img_reference_isp, img_annual_nlcd_isp, img_conus_isp):
        img_isp[(img_isp < 0) | (img_isp > 100)] = np.nan

    return gpd_sample, img_reference_isp, img_annual_nlcd_isp, img_conus_isp


def plot_isp_validation(array_estimation, array_reference, data_name, period_label,
                        cbar_label='Log count', flag_reg_line=True, bins='log'):
    """Plot one ISP validation scatterplot using the project plotting helper."""
    array_estimation = np.asarray(array_estimation).flatten()
    array_reference = np.asarray(array_reference).flatten()
    mask_valid = np.isfinite(array_estimation) & np.isfinite(array_reference)
    if not mask_valid.any():
        raise ValueError(f'No valid paired ISP values for {data_name}.')

    estimation_valid = array_estimation[mask_valid]
    reference_valid = array_reference[mask_valid]
    plot_validation_scatterplot(
        x=estimation_valid,
        y=reference_valid,
        x_label=data_name,
        y_label='Reference',
        cbar_label='Log count',
        title=f'{data_name} evaluation ({period_label})',
        errors_stats_plot=Error_statistical(estimation_valid, reference_valid),
        figsize=(14, 10),
        xlim=(-2, 102),
        ylim=(-2, 102),
        flag_1_to_1=True,
        flag_reg_line=flag_reg_line,
        bins=bins,
        gridsize=50,
    )


def get_accuracy_record(data_name, resolution, array_mapped, array_reference):
    """Calculate unweighted accuracy using the same valid evaluation units."""
    array_mapped = np.asarray(array_mapped, dtype=float).ravel()
    array_reference = np.asarray(array_reference, dtype=float).ravel()
    if array_mapped.shape != array_reference.shape:
        raise ValueError('Mapped and reference arrays must have the same shape.')

    mask_valid = np.isfinite(array_mapped) & np.isfinite(array_reference)
    n_valid = int(mask_valid.sum())
    if n_valid == 0:
        raise ValueError(f'No valid paired values for {data_name} at {resolution} m.')

    mapped_valid = array_mapped[mask_valid]
    reference_valid = array_reference[mask_valid]
    error_stats = Error_statistical(mapped_valid, reference_valid)
    return {
        'Data': data_name,
        'Resolution (m)': int(resolution),
        'N': n_valid,
        'Mean reference %ISA': np.mean(reference_valid),
        'Mean mapped %ISA': np.mean(mapped_valid),
        'Bias (%)': error_stats.Bias,
        'MAE (%)': error_stats.MAE,
        'RMSE (%)': error_stats.RMSE,
        'R2': error_stats.R_square,
    }


def get_stratified_mean(array_values, array_strata, weight_ns_mean, weight_is_mean):
    """Calculate an area-adjusted mean using the CONUS-defined NS/IS strata."""
    array_values = np.asarray(array_values, dtype=float).ravel()
    array_strata = np.asarray(array_strata, dtype=float).ravel()
    if array_values.shape != array_strata.shape:
        raise ValueError('Value and strata arrays must have the same shape.')

    mean_adjusted = 0.0
    stratum_found = False
    for mask_stratum, weight in (
        (array_strata == 0, weight_ns_mean),
        (array_strata > 0, weight_is_mean),
    ):
        if mask_stratum.any():
            stratum_mean = np.nanmean(array_values[mask_stratum])
            if np.isfinite(stratum_mean):
                mean_adjusted += weight * stratum_mean
                stratum_found = True

    if not stratum_found:
        raise ValueError('No valid values in either sampling stratum.')
    return mean_adjusted


def get_nlcd_adjust_accuracy(array_annual_nlcd_isp, array_conus_isp, array_reference_isp,
                             weight_ns_mean_conus, weight_is_mean_conus,
                             print_flag=False):
    """
        get the adjusted accuracy of the Annual NLCD dataset under strata change

        The error statistics are calculated for the four cross-classified strata:

        CONUS ISP = 0 & Annual NLCD ISP = 0
        CONUS ISP > 0 & Annual NLCD ISP = 0
        CONUS ISP = 0 & Annual NLCD ISP > 0
        CONUS ISP > 0 & Annual NLCD ISP > 0

        The cross-classified strata proportions are then weighted by the original
        CONUS ISP strata weights (weight_ns_mean_conus, weight_is_mean_conus).

        :return: (bias_nlcd_adjust, mae_nlcd_adjust, rmse_nlcd_adjust)
    """

    array_annual_nlcd_isp = np.asarray(array_annual_nlcd_isp, dtype=float).ravel()
    array_conus_isp = np.asarray(array_conus_isp, dtype=float).ravel()
    array_reference_isp = np.asarray(array_reference_isp, dtype=float).ravel()
    if not (array_annual_nlcd_isp.shape == array_conus_isp.shape == array_reference_isp.shape):
        raise ValueError('Annual NLCD, CONUS, and reference arrays must have the same shape.')

    # Only pixel pairs with valid ISP values in all three arrays are evaluated.
    mask_valid = (np.isfinite(array_annual_nlcd_isp)
                  & np.isfinite(array_conus_isp)
                  & np.isfinite(array_reference_isp))
    if not mask_valid.any():
        raise ValueError('No valid paired ISP values for the Annual NLCD assessment.')

    array_annual_nlcd_isp = array_annual_nlcd_isp[mask_valid]
    array_conus_isp = array_conus_isp[mask_valid]
    array_reference_isp = array_reference_isp[mask_valid]

    # 1 - natural surface (ISP = 0), 2 - impervious surface (ISP > 0)
    conus_is_stratum = array_conus_isp > 0
    nlcd_is_stratum = array_annual_nlcd_isp > 0

    mask_ns_ns = (~conus_is_stratum) & (~nlcd_is_stratum)
    mask_is_ns = conus_is_stratum & (~nlcd_is_stratum)
    mask_ns_is = (~conus_is_stratum) & nlcd_is_stratum
    mask_is_is = conus_is_stratum & nlcd_is_stratum

    error_stats_nlcd_ns_ns = Error_statistical(array_annual_nlcd_isp[mask_ns_ns], array_reference_isp[mask_ns_ns])
    error_stats_nlcd_is_ns = Error_statistical(array_annual_nlcd_isp[mask_is_ns], array_reference_isp[mask_is_ns])
    error_stats_nlcd_ns_is = Error_statistical(array_annual_nlcd_isp[mask_ns_is], array_reference_isp[mask_ns_is])
    error_stats_nlcd_is_is = Error_statistical(array_annual_nlcd_isp[mask_is_is], array_reference_isp[mask_is_is])

    # Set Bias, MAE, RMSE to 0 if there is no sample in a stratum.
    for error_stats in (error_stats_nlcd_ns_ns, error_stats_nlcd_is_ns,
                        error_stats_nlcd_ns_is, error_stats_nlcd_is_is):
        if error_stats.N == 0:
            error_stats.Bias = 0
            error_stats.MAE = 0
            error_stats.RMSE = 0

    if print_flag:
        error_stats_nlcd_ns_ns.print_error_stats()
        error_stats_nlcd_is_ns.print_error_stats()
        error_stats_nlcd_ns_is.print_error_stats()
        error_stats_nlcd_is_is.print_error_stats()

    # Cross tabulation of the CONUS and Annual NLCD strata, normalized by row
    # (the original CONUS ISP stratum).
    array_cross_tab_strata_change = np.array([
        [mask_ns_ns.sum(), mask_ns_is.sum()],
        [mask_is_ns.sum(), mask_is_is.sum()],
    ], dtype=float)
    array_cross_tab_strata_change = (
        array_cross_tab_strata_change
        / np.nansum(array_cross_tab_strata_change, axis=1, keepdims=True)
    )

    bias_nlcd_adjust = (array_cross_tab_strata_change[0, 0] * weight_ns_mean_conus * error_stats_nlcd_ns_ns.Bias
                        + array_cross_tab_strata_change[0, 1] * weight_ns_mean_conus * error_stats_nlcd_ns_is.Bias
                        + array_cross_tab_strata_change[1, 0] * weight_is_mean_conus * error_stats_nlcd_is_ns.Bias
                        + array_cross_tab_strata_change[1, 1] * weight_is_mean_conus * error_stats_nlcd_is_is.Bias)

    mae_nlcd_adjust = (array_cross_tab_strata_change[0, 0] * weight_ns_mean_conus * error_stats_nlcd_ns_ns.MAE
                       + array_cross_tab_strata_change[0, 1] * weight_ns_mean_conus * error_stats_nlcd_ns_is.MAE
                       + array_cross_tab_strata_change[1, 0] * weight_is_mean_conus * error_stats_nlcd_is_ns.MAE
                       + array_cross_tab_strata_change[1, 1] * weight_is_mean_conus * error_stats_nlcd_is_is.MAE)

    rmse_nlcd_adjust = np.sqrt((array_cross_tab_strata_change[0, 0] * weight_ns_mean_conus * error_stats_nlcd_ns_ns.RMSE * error_stats_nlcd_ns_ns.RMSE
                                + array_cross_tab_strata_change[0, 1] * weight_ns_mean_conus * error_stats_nlcd_ns_is.RMSE * error_stats_nlcd_ns_is.RMSE
                                + array_cross_tab_strata_change[1, 0] * weight_is_mean_conus * error_stats_nlcd_is_ns.RMSE * error_stats_nlcd_is_ns.RMSE
                                + array_cross_tab_strata_change[1, 1] * weight_is_mean_conus * error_stats_nlcd_is_is.RMSE * error_stats_nlcd_is_is.RMSE))

    return (bias_nlcd_adjust, mae_nlcd_adjust, rmse_nlcd_adjust)


def calculate_area_adjusted_accuracy(array_reference_isp,
                                     array_annual_nlcd_isp,
                                     array_conus_isp,
                                     weight_ns_mean,
                                     weight_is_mean):
    """Calculate Table-S3-style point estimates, without bootstrapping."""
    mean_reference = get_stratified_mean(
        array_reference_isp, array_conus_isp, weight_ns_mean, weight_is_mean,
    )
    bias_conus, mae_conus, rmse_conus = calculate_unbias_accuracy(
        array_conus_isp=array_conus_isp,
        array_reference_isp=array_reference_isp,
        weight_ns_mean=weight_ns_mean,
        weight_is_mean=weight_is_mean,
        print_flag=False,
    )

    bias_nlcd, mae_nlcd, rmse_nlcd = get_nlcd_adjust_accuracy(
        array_annual_nlcd_isp=array_annual_nlcd_isp,
        array_conus_isp=array_conus_isp,
        array_reference_isp=array_reference_isp,
        weight_ns_mean_conus=weight_ns_mean,
        weight_is_mean_conus=weight_is_mean,
        print_flag=False,
    )

    records = []
    for data_name, array_mapped, bias, mae, rmse in (
        ('CONUS %ISA', array_conus_isp, bias_conus, mae_conus, rmse_conus),
        ('Annual NLCD %ISA', array_annual_nlcd_isp, bias_nlcd, mae_nlcd, rmse_nlcd),
    ):
        mean_mapped = get_stratified_mean(
            array_mapped, array_conus_isp, weight_ns_mean, weight_is_mean,
        )
        if not np.isfinite(mean_reference) or mean_reference == 0:
            relative_bias = np.nan
            relative_mae = np.nan
        else:
            relative_bias = bias / mean_reference * 100
            relative_mae = mae / mean_reference * 100
        records.append({
            'Data': data_name,
            'Mean reference %ISA': mean_reference,
            'Mean mapped %ISA': mean_mapped,
            'Bias (%)': bias,
            'Relative bias (%)': relative_bias,
            'MAE (%)': mae,
            'Relative MAE (%)': relative_mae,
            'RMSE (%)': rmse,
        })

    return pd.DataFrame(records)


def calculate_nested_window_accuracy(array_reference_isp_sum,
                                     array_annual_nlcd_isp_sum,
                                     array_conus_isp_sum):
    """Calculate accuracy for windows centred on each sample pixel."""
    records = []
    for data_name, array_mapped_sum in (
        ('CONUS %ISA', array_conus_isp_sum),
        ('Annual NLCD %ISA', array_annual_nlcd_isp_sum),
    ):
        for i_resolution, resolution in enumerate(ARRAY_RESOLUTION):
            records.append(get_accuracy_record(
                data_name,
                resolution,
                array_mapped_sum[i_resolution],
                array_reference_isp_sum[i_resolution],
            ))
    return pd.DataFrame(records)


def get_stratum_output(gpd_sample, array_annual_nlcd_isp, array_conus_isp):
    """Report central-pixel ISP values and NS/IS strata for every sample block."""
    array_annual_nlcd_isp = np.asarray(array_annual_nlcd_isp, dtype=float).ravel()
    array_conus_isp = np.asarray(array_conus_isp, dtype=float).ravel()
    if not len(gpd_sample) == len(array_annual_nlcd_isp) == len(array_conus_isp):
        raise ValueError('Sample metadata and central-pixel arrays must have equal lengths.')

    def get_stratum_labels(array_isp):
        return np.where(
            ~np.isfinite(array_isp), 'Missing',
            np.where(array_isp == 0, 'NS', 'IS'),
        )

    conus_stratum = get_stratum_labels(array_conus_isp)
    annual_nlcd_stratum = get_stratum_labels(array_annual_nlcd_isp)
    df_stratum = gpd_sample[['sample_id', 'year']].reset_index(drop=True).copy()
    df_stratum['CONUS central %ISA'] = array_conus_isp
    df_stratum['Annual NLCD central %ISA'] = array_annual_nlcd_isp
    df_stratum['CONUS stratum'] = conus_stratum
    df_stratum['Annual NLCD stratum'] = annual_nlcd_stratum
    df_stratum['Stratum combination'] = np.char.add(
        np.char.add(conus_stratum.astype(str), '-'),
        annual_nlcd_stratum.astype(str),
    )
    return df_stratum


def aggregate_fixed_support(img_isp, aggregation_factor):
    """Aggregate complete 9x9 chips into non-overlapping square supports."""
    img_isp = np.asarray(img_isp, dtype=float)
    n_sample, n_rows, n_cols = img_isp.shape
    if n_rows != SAMPLE_BLOCK_SIZE or n_cols != SAMPLE_BLOCK_SIZE:
        raise ValueError(f'Expected {SAMPLE_BLOCK_SIZE}x{SAMPLE_BLOCK_SIZE} sample chips.')
    if SAMPLE_BLOCK_SIZE % aggregation_factor != 0:
        raise ValueError('The aggregation factor must divide the 9-pixel chip size.')

    n_group = SAMPLE_BLOCK_SIZE // aggregation_factor
    img_reshaped = img_isp.reshape(
        n_sample, n_group, aggregation_factor, n_group, aggregation_factor,
    )
    img_aggregated = np.nanmean(img_reshaped, axis=(2, 4))
    return img_aggregated.reshape(n_sample, n_group * n_group)


def calculate_fixed_support_accuracy(img_reference_isp,
                                     img_annual_nlcd_isp,
                                     img_conus_isp,
                                     array_resolution=(30, 90, 270)):
    """Calculate accuracy after aggregating the same full 9x9 support."""
    records = []
    for data_name, img_mapped in (
        ('CONUS %ISA', img_conus_isp),
        ('Annual NLCD %ISA', img_annual_nlcd_isp),
    ):
        for resolution in array_resolution:
            aggregation_factor = int(resolution // 30)
            if aggregation_factor * 30 != resolution:
                raise ValueError('Fixed-support resolutions must be multiples of 30 m.')
            array_reference = aggregate_fixed_support(
                img_reference_isp, aggregation_factor,
            )
            array_mapped = aggregate_fixed_support(img_mapped, aggregation_factor)
            records.append(get_accuracy_record(
                data_name, resolution, array_mapped, array_reference,
            ))
    return pd.DataFrame(records)


# def main():
if __name__ == '__main__':

    gpd_sample, img_reference_isp, img_annual_nlcd_isp, img_conus_isp = \
        load_evaluation_sample_chips()

    # (1) Accuracy at different spatial resolutions (sample-block means).
    (df_accuracy_resolution,
     array_reference_isp_sum,
     array_annual_nlcd_isp_sum,
     array_conus_isp_sum) = get_accuracy_report_different_resolution(
        img_reference_isp,
        img_annual_nlcd_isp,
        img_conus_isp,
        SAMPLE_BLOCK_RADIUS,
        array_resolution=ARRAY_RESOLUTION,
    )

    # (2) Pixel-level accuracy for each sample block and all blocks together.
    df_accuracy_sample_block = get_accuracy_report_sample(
        img_reference_isp,
        img_annual_nlcd_isp,
        img_conus_isp,
        len_sample=len(gpd_sample),
    )

    print('\nAccuracy at different resolutions:')
    print(df_accuracy_resolution.to_string(index=False))
    print('\nAccuracy for each sample block:')
    print(df_accuracy_sample_block.to_string(index=False))

    # (3) Pixel-level validation scatterplots for both ISP products.
    # period_label = '1990-1999 samples'
    # plot_isp_validation(
    #     img_annual_nlcd_isp, img_reference_isp, 'Annual NLCD ISP', period_label,
    # )
    # plot_isp_validation(
    #     img_conus_isp, img_reference_isp, 'CONUS ISP', period_label,
    # )
    #
    # # Also reproduce the reference script's 30 m sample-block scatterplots.
    # plot_isp_validation(
    #     array_annual_nlcd_isp_sum[0], array_reference_isp_sum[0],
    #     'Annual NLCD ISP', '30 m sample-block means, 1990-1999',
    #     cbar_label='Count', flag_reg_line=False, bins=None,
    # )
    # plot_isp_validation(
    #     array_conus_isp_sum[0], array_reference_isp_sum[0],
    #     'CONUS ISP', '30 m sample-block means, 1990-1999',
    #     cbar_label='Count', flag_reg_line=False, bins=None,
    # )

    # (4) Central-pixel ISP values and NS/IS stratum membership by sample block.
    # NS: ISP = 0; IS: ISP > 0. The combination is CONUS stratum-NLCD stratum.
    df_stratum = get_stratum_output(
        gpd_sample,
        array_annual_nlcd_isp_sum[0],
        array_conus_isp_sum[0],
    )
    print('\nSample-block central-pixel ISP values and strata:')
    print(df_stratum.to_string(index=False))

    # (5) Area-adjusted central-pixel accuracy for both products. The sampling
    # strata are defined by CONUS ISP; Annual NLCD uses strata-change adjustment.
    # Only point estimates are calculated here (no bootstrap confidence intervals).
    weight_ns_mean, weight_is_mean = get_ns_is_weight(
        array_target_year=ARRAY_TARGET_YEAR,
    )
    df_area_adjusted = calculate_area_adjusted_accuracy(
        array_reference_isp_sum[0],
        array_annual_nlcd_isp_sum[0],
        array_conus_isp_sum[0],
        weight_ns_mean,
        weight_is_mean,
    )

    # (6) Table-S4-style accuracy under two different support designs.
    df_nested_window = calculate_nested_window_accuracy(
        array_reference_isp_sum,
        array_annual_nlcd_isp_sum,
        array_conus_isp_sum,
    )
    df_fixed_support = calculate_fixed_support_accuracy(
        img_reference_isp,
        img_annual_nlcd_isp,
        img_conus_isp,
    )

    print(f'\nNS weight: {weight_ns_mean:.6f}; IS weight: {weight_is_mean:.6f}')
    print('\nArea-adjusted accuracy (central pixel; no bootstrapping):')
    print(df_area_adjusted.to_string(index=False))
    print('\nNested windows centred on the sample pixel:')
    print(df_nested_window.to_string(index=False))
    print('\nFixed 9x9-pixel support aggregated to coarser resolutions:')
    print(df_fixed_support.to_string(index=False))

    # Results are only printed; no output files are written.


# if __name__ == '__main__':
#     main()
