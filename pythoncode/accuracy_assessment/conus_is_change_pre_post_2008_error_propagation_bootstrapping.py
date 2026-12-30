"""
    Propagate the 7-strata IS change-type errors to the CONUS net IS growth and its intensification
    share with stratified bootstrapping of the reference samples (Table S16 confidence intervals).

    The full-sample point estimates come from conus_is_change_pre_post_2008_error_propagation.py.
    Only the accuracy assessment sample is resampled; the annual census pixel counts, the annual
    mapped IS-change areas and the error-propagation formula are held fixed.

    Resampling scheme
    -----------------
    The sample is stratified by the mapped IS change type (7 strata). Within one sample section,
    every stratum keeps its own sample size n_h and its units are drawn with replacement. The
    sample_id of the resampled units of every replicate are saved in the output csv files so that
    each replicate can be reproduced and checked.

    (1) Pixel counts
        The n_h resampled units of stratum h give a new row of the error matrix
        P_b(ref = c | map = h) from the reference labels of the resampled units. Resampling the
        units with replacement is the unit-level counterpart of drawing the reference counts from
        Multinomial(n_h, p_h), which is the same distribution. Commission and omission errors are
        both propagated.

    (2) IS area change
        Units of the four IS-change strata are resampled with replacement (the same number of
        units as observed) and the row is reweighted by the mapped |dIS| of the resampled units,

            Q_b(h, c) = sum(|dIS| of resampled units with map = h, ref = c)
                        / sum(|dIS| of resampled units with map = h)

        Omitted changes have no mapped magnitude, so only commission errors are propagated, as in
        the IS-area adjustment of Table S16.

    Every adjusted quantity has its own independent bootstrap:
        pixel_count_adjusted_period_specific : pre_2008 and post_2008 count-based reselections
        pixel_count_adjusted_stable          : full_period count-based reselections
        is_area_adjusted_period_specific     : pre_2008 and post_2008 |dIS|-weighted reselections
        is_area_adjusted_stable              : full_period |dIS|-weighted reselections
    The two mapped quantities (pixel_count_mapped, is_area_mapped) are census values without
    sample-based error and are not bootstrapped. For every replicate the six Table S16 metrics are
    recalculated, and the 2.5th and 97.5th percentiles of the replicates give the 95% confidence
    intervals printed in brackets.

    Outputs
    -------
    Four replicate csv files are written to
    results/accuracy_assessment/conus_is_change_type/bootstrapping/:
        {quantity_key}_bootstrapping_{bootstrapping_times}.csv
    with the columns bootstrapping_id, the six metrics and the resampled sample_id
    (sample_id_select_full_period, or sample_id_select_pre_2008 and sample_id_select_post_2008).
    The Table S16 summary with the 95% confidence intervals is printed. No other file is saved.
"""

import os
import sys
import warnings
from os.path import join, dirname, abspath

import numpy as np
import pandas as pd

# the project root is derived from the location of this file so that the script can be run from anywhere
rootpath = abspath(join(dirname(abspath(__file__)), '..', '..'))
path_pythoncode = join(rootpath, 'pythoncode')
sys.path.append(path_pythoncode)

from accuracy_assessment.conus_is_change_pre_post_2008_error_propagation import (
    ADJUSTMENT_PERIOD_SPECIFIC,
    ADJUSTMENT_STABLE,
    DICT_QUANTITY_LABEL,
    INDEX_DECLINE,
    INDEX_EXPANSION,
    INDEX_INTENSIFICATION,
    INDEX_REVERSAL,
    LIST_QUANTITY_KEY,
    LIST_SECTION,
    LIST_WINDOW,
    SECTION_STABLE,
    build_error_rates,
    build_quantity_arrays,
    build_summary_table,
    build_valid_sample_dataframe,
    calculate_intensification_share,
    get_annual_is_change_area,
    get_annual_pixel_count,
    get_net_growth,
    get_section_name_for_year,
)

# folder of the bootstrap replicate csv files
PATH_BOOTSTRAPPING_FOLDER = join(rootpath, 'results', 'accuracy_assessment',
                                 'conus_is_change_type', 'bootstrapping')

# row labels of the Table S16 summary, identical to build_summary_table of the point-estimate script
LABEL_REDUCTION = 'Reduction of net IS growth (%)'
LABEL_RECOVERY = 'Recovery of net IS growth (%)'
LIST_LABEL_SHARE = [f'Intensification share, {window_label} (%)' for (window_label, _) in LIST_WINDOW]
LABEL_SHARE_CHANGE = (f'Change in share, {LIST_WINDOW[0][0]} to {LIST_WINDOW[-1][0]} '
                      f'(percentage points)')
LIST_RESULT_LABEL = [LABEL_REDUCTION, LABEL_RECOVERY] + LIST_LABEL_SHARE + [LABEL_SHARE_CHANGE]

# short column names of the bootstrap csv files, in the same order as LIST_RESULT_LABEL
LIST_RESULT_COLUMN = ['reduction_net_is_growth_pct',
                      'recovery_net_is_growth_pct',
                      'intensification_share_2005_2008_pct',
                      'intensification_share_2008_2011_pct',
                      'intensification_share_2017_2020_pct',
                      'change_share_2005_2008_to_2017_2020_pp']
DICT_RESULT_COLUMN = dict(zip(LIST_RESULT_LABEL, LIST_RESULT_COLUMN))

# the four adjusted quantities that get a confidence interval (the two mapped columns are census values)
LIST_BOOTSTRAP_QUANTITY_KEY = [quantity_key for quantity_key in LIST_QUANTITY_KEY
                               if quantity_key not in ('pixel_count_mapped', 'is_area_mapped')]

# 1-based codes of the four IS-change strata (expansion, intensification, decline, reversal)
LIST_CHANGE_STRATUM_CODE = [INDEX_EXPANSION + 1, INDEX_INTENSIFICATION + 1,
                            INDEX_DECLINE + 1, INDEX_REVERSAL + 1]


def bootstrap_count_error_rates(df_valid, list_section=LIST_SECTION,
                                bootstrapping_times=10000, random_seed=42):
    """
        Stratified unit-resampling bootstrap of the count-based error matrix of every section.

        In stratum h the n_h observed sample units are drawn with replacement (the same number of
        units as observed); the reference labels of the resampled units give the row
        P_b(ref = c | map = h) of replicate b. The reference-class counts are distributed as
        Multinomial(n_h, p_h), the same as drawing n_h units with replacement. Both commission and
        omission errors are propagated. The resampled sample_id are returned for reproduction.

        :param df_valid: dataframe of the valid samples
        :param list_section: list of (section name, first year_1, last year_1)
        :param bootstrapping_times: number of bootstrap replicates
        :param random_seed: random seed for reproducibility
        :return: (dict_bootstrap_error_rate, dict_sample_id_select)
                 section name -> (bootstrapping_times, 7, 7) array of P_b(ref | map);
                 section name -> (bootstrapping_times, n_section) array of resampled sample_id,
                 ordered by mapped stratum 1..7 and then by draw order
    """

    rng = np.random.default_rng(random_seed)
    dict_bootstrap_error_rate = {}
    dict_sample_id_select = {}

    for (section_name, year_1_start, year_1_end) in list_section:
        df_section = df_valid[df_valid['year_1'].between(year_1_start, year_1_end)]
        if df_section.empty:
            raise ValueError(f'no samples in section {year_1_start}-{year_1_end}')

        array_map = df_section['map_code'].to_numpy(dtype=int)
        array_ref = df_section['ref_code'].to_numpy(dtype=int) - 1
        array_sample_id = df_section['sample_id'].to_numpy(dtype=np.int32)

        array_bootstrap = np.zeros((bootstrapping_times, 7, 7), dtype=float)
        list_sample_id_select = []

        for stratum_code in range(1, 8):
            mask_stratum = array_map == stratum_code
            number_stratum = int(mask_stratum.sum())
            if number_stratum == 0:
                raise ValueError(f'stratum {stratum_code} has no sample in section {section_name}')

            array_ref_stratum = array_ref[mask_stratum]
            array_id_stratum = array_sample_id[mask_stratum]

            # draw n_h units with replacement in every stratum
            array_index = rng.integers(0, number_stratum,
                                       size=(bootstrapping_times, number_stratum))
            array_ref_select = array_ref_stratum[array_index]
            list_sample_id_select.append(array_id_stratum[array_index])

            for ref_index in range(7):
                array_bootstrap[:, stratum_code - 1, ref_index] = (
                    (array_ref_select == ref_index).sum(axis=1) / number_stratum)

        dict_bootstrap_error_rate[section_name] = array_bootstrap
        dict_sample_id_select[section_name] = np.concatenate(list_sample_id_select, axis=1)

    return dict_bootstrap_error_rate, dict_sample_id_select


def bootstrap_area_error_rates(df_valid, list_section=LIST_SECTION,
                               bootstrapping_times=10000, random_seed=42):
    """
        Stratified unit-resampling bootstrap of the mapped-|dIS|-weighted error matrix.

        Within each of the four IS-change strata (expansion, intensification, decline, reversal)
        the n_h observed sample units are drawn with replacement, and the row of Q_b(ref | map) is
        recalculated from the resampled units weighted by their mapped |dIS|:

            Q_b(h, c) = sum(|dIS| of resampled units with map = h, ref = c)
                        / sum(|dIS| of resampled units with map = h)

        The stable strata have zero mapped |dIS|, so their rows stay zero and only commission
        errors are propagated, matching the IS-area adjustment of Table S16. The resampled
        sample_id of the four change strata are returned for reproduction.

        :param df_valid: dataframe of the valid samples, including abs_dIS
        :param list_section: list of (section name, first year_1, last year_1)
        :param bootstrapping_times: number of bootstrap replicates
        :param random_seed: random seed for reproducibility
        :return: (dict_bootstrap_error_rate, dict_sample_id_select)
                 section name -> (bootstrapping_times, 7, 7) array of Q_b(ref | map);
                 section name -> (bootstrapping_times, n_change_section) array of resampled
                 sample_id, ordered by mapped stratum 3..6 and then by draw order
    """

    rng = np.random.default_rng(random_seed)
    dict_bootstrap_error_rate = {}
    dict_sample_id_select = {}

    for (section_name, year_1_start, year_1_end) in list_section:
        df_section = df_valid[df_valid['year_1'].between(year_1_start, year_1_end)]
        if df_section.empty:
            raise ValueError(f'no samples in section {year_1_start}-{year_1_end}')

        array_map = df_section['map_code'].to_numpy(dtype=int)
        array_ref = df_section['ref_code'].to_numpy(dtype=int) - 1
        array_sample_id = df_section['sample_id'].to_numpy(dtype=np.int32)
        array_abs_dis = df_section['abs_dIS'].to_numpy(dtype=float)

        if not np.isfinite(array_abs_dis).all() or np.any(array_abs_dis < 0):
            raise ValueError('abs_dIS must be finite and non-negative')

        array_bootstrap = np.zeros((bootstrapping_times, 7, 7), dtype=float)
        list_sample_id_select = []

        for stratum_code in LIST_CHANGE_STRATUM_CODE:
            mask_stratum = array_map == stratum_code
            number_stratum = int(mask_stratum.sum())
            if number_stratum == 0:
                raise ValueError(f'stratum {stratum_code} has no sample in section {section_name}')

            array_weight_stratum = array_abs_dis[mask_stratum]
            if array_weight_stratum.sum() <= 0:
                raise ValueError(f'stratum {stratum_code} has no mapped magnitude '
                                 f'in section {section_name}')

            array_ref_stratum = array_ref[mask_stratum]
            array_id_stratum = array_sample_id[mask_stratum]

            # draw n_h units with replacement in every change stratum
            array_index = rng.integers(0, number_stratum,
                                       size=(bootstrapping_times, number_stratum))
            array_weight_select = array_weight_stratum[array_index]
            array_ref_select = array_ref_stratum[array_index]
            array_total_select = array_weight_select.sum(axis=1)
            list_sample_id_select.append(array_id_stratum[array_index])

            for ref_index in range(7):
                array_class_weight = (array_weight_select
                                      * (array_ref_select == ref_index)).sum(axis=1)
                array_bootstrap[:, stratum_code - 1, ref_index] = (array_class_weight
                                                                   / array_total_select)

        dict_bootstrap_error_rate[section_name] = array_bootstrap
        dict_sample_id_select[section_name] = np.concatenate(list_sample_id_select, axis=1)

    return dict_bootstrap_error_rate, dict_sample_id_select


def format_sample_id_select(array_sample_id_select):
    """
        Format the resampled sample_id of every replicate as one space-separated string.

        :param array_sample_id_select: (bootstrapping_times, n_select) array of resampled sample_id
        :return: list of bootstrapping_times strings, sample_id in draw order
    """

    return [' '.join(array_row.astype(str)) for array_row in array_sample_id_select]


def propagate_error_rate_bootstrap(array_stratum, dict_bootstrap_error_rate,
                                   array_year_1, adjustment):
    """
        Batched version of propagate_error_rate: every bootstrap replicate uses its own error
        matrix,

            A_b[c, t] = sum_h X[h, t] * rate_{b, t}(h, c)

        :param array_stratum: (n_year, 7) annual quantity of each mapped stratum
        :param dict_bootstrap_error_rate: dict of section name -> (n_bootstrap, 7, 7) error matrix
        :param array_year_1: (n_year,) year_1 of each annual record
        :param adjustment: 'stable_period' or 'period_specific'
        :return: (n_bootstrap, n_year, 7) adjusted quantity of each reference class
    """

    array_stratum = np.asarray(array_stratum, dtype=float)
    array_year_1 = np.asarray(array_year_1)

    if adjustment == ADJUSTMENT_STABLE:
        array_rate = dict_bootstrap_error_rate[SECTION_STABLE]
        return np.einsum('th,bhc->btc', array_stratum, array_rate)

    if adjustment == ADJUSTMENT_PERIOD_SPECIFIC:
        return np.stack([
            np.einsum('h,bhc->bc', array_stratum[year_index],
                      dict_bootstrap_error_rate[get_section_name_for_year(year_1)])
            for year_index, year_1 in enumerate(array_year_1)], axis=1)

    raise ValueError(f'unknown adjustment: {adjustment}')


def summarize_bootstrap(array_value, array_year_1):
    """
        Table S16 metrics of every bootstrap replicate.

        :param array_value: (n_bootstrap, n_year, 7) adjusted quantity of each reference class
        :param array_year_1: (n_year,) year_1 of each annual record
        :return: dataframe with bootstrapping_id and one column per Table S16 metric
    """

    list_window_mask = [np.isin(array_year_1, years) for (_, years) in LIST_WINDOW]

    # net IS growth of every replicate and year, then the window means
    array_net_growth = get_net_growth(array_value)
    array_window_mean = np.stack([array_net_growth[:, mask].mean(axis=1)
                                  for mask in list_window_mask], axis=1)

    array_reduction = (array_window_mean[:, 1] / array_window_mean[:, 0] - 1) * 100
    array_recovery = array_window_mean[:, 2] / array_window_mean[:, 0] * 100

    # window shares aggregate the counts / areas of the three years before dividing
    list_window_share = []
    for mask in list_window_mask:
        array_window_value = array_value[:, mask, :].sum(axis=1)
        list_window_share.append(calculate_intensification_share(array_window_value))
    array_share_change = list_window_share[-1] - list_window_share[0]

    dict_column = {LIST_RESULT_COLUMN[0]: array_reduction,
                   LIST_RESULT_COLUMN[1]: array_recovery,
                   LIST_RESULT_COLUMN[2]: list_window_share[0],
                   LIST_RESULT_COLUMN[3]: list_window_share[1],
                   LIST_RESULT_COLUMN[4]: list_window_share[2],
                   LIST_RESULT_COLUMN[5]: array_share_change}

    df_bootstrap = pd.DataFrame(dict_column)
    df_bootstrap.insert(0, 'bootstrapping_id',
                        np.arange(1, array_value.shape[0] + 1, dtype=int))

    return df_bootstrap


def print_table_s16(df_summary_point, dict_df_bootstrap, bootstrapping_times=10000):
    """
        Print Table S16: the full-sample point estimates of every quantity, with the 95%
        confidence intervals (2.5th and 97.5th percentiles of the bootstrap replicates) in
        brackets for the four adjusted quantities.

        :param df_summary_point: summary dataframe of build_summary_table (full-sample estimates)
        :param dict_df_bootstrap: dict of quantity key -> bootstrap replicate dataframe
        :param bootstrapping_times: number of bootstrap replicates for the table caption
        :return: dataframe of the printed table
    """

    if list(df_summary_point.index) != LIST_RESULT_LABEL:
        raise ValueError('unexpected row labels in the full-sample summary table')

    dict_column = {}
    for quantity_key in LIST_QUANTITY_KEY:
        str_column = DICT_QUANTITY_LABEL[quantity_key]
        array_point = df_summary_point[str_column].to_numpy(dtype=float)

        if quantity_key not in dict_df_bootstrap:
            dict_column[str_column] = [f'{point_value:.1f}' for point_value in array_point]
            continue

        df_bootstrap = dict_df_bootstrap[quantity_key]
        list_cell = []
        for row_label, point_value in zip(LIST_RESULT_LABEL, array_point):
            column_name = DICT_RESULT_COLUMN[row_label]
            value_low, value_high = np.percentile(df_bootstrap[column_name], [2.5, 97.5])
            list_cell.append(f'{point_value:.1f} [{value_low:.1f}, {value_high:.1f}]')
        dict_column[str_column] = list_cell

    df_table = pd.DataFrame(dict_column, index=LIST_RESULT_LABEL)
    df_table.index.name = 'Quantity'

    print('\nTable S16. National reduction and recovery percentages of net IS growth, and share of')
    print('intensification in gross IS gains (expansion plus intensification), before and after')
    print('adjustment for the errors of the change maps. Numbers in brackets give 95% confidence')
    print(f'intervals from {bootstrapping_times:,} bootstrap resamples of the reference samples.')
    print('Period-specific errors were estimated separately for 2000-2008 and 2009-2020; stable')
    print('errors were estimated from all samples of 2000-2020. The adjustment of pixel counts')
    print('accounts for commission and omission errors. The adjustment of IS area weights the')
    print('reference samples by the size of their mapped %ISA change and accounts for commission')
    print('errors only, because omitted changes have no mapped magnitude.')
    print(df_table.to_string())

    return df_table


# def main():
if __name__ == '__main__':

    sample_folder = 'v3_conus_2000_2020'
    isp_folder = 'individual_year_tile_post_processing_binary_is_ndvi015_sm'

    bootstrapping_times = 10000
    random_seed = 42

    warnings.filterwarnings('ignore')

    df_valid = build_valid_sample_dataframe(sample_folder=sample_folder, isp_folder=isp_folder)
    print(f'number of valid samples: {len(df_valid)}')
    for (section_name, year_1_start, year_1_end) in LIST_SECTION:
        n_sample = int(df_valid['year_1'].between(year_1_start, year_1_end).sum())
        print(f'{section_name}: {n_sample} samples (year_1 {year_1_start}-{year_1_end})')

    df_count = get_annual_pixel_count(year_1_start=2000, year_1_end=2019)
    df_area_change = get_annual_is_change_area(year_1_start=2000, year_1_end=2019)
    array_year_1 = df_count['year_1'].to_numpy(dtype=int)

    # full-sample (point) estimates, identical to conus_is_change_pre_post_2008_error_propagation.py
    dict_count_error_rate, dict_area_error_rate = build_error_rates(df_valid=df_valid)
    dict_quantity_point = build_quantity_arrays(df_count=df_count,
                                                df_area_change=df_area_change,
                                                dict_count_error_rate=dict_count_error_rate,
                                                dict_area_error_rate=dict_area_error_rate)
    df_summary_point = build_summary_table(array_year_1=array_year_1,
                                           dict_quantity=dict_quantity_point)

    array_count_mapped = dict_quantity_point['pixel_count_mapped']
    array_area_mapped = dict_quantity_point['is_area_mapped']

    # stratified bootstrap of the error matrices of the three sample sections; the count-based and
    # the |dIS|-weighted bootstraps use independent random streams
    print(f'\nstratified bootstrap of the count-based error matrices ({bootstrapping_times} replicates)...')
    dict_count_bootstrap, dict_count_select = bootstrap_count_error_rates(
        df_valid=df_valid, bootstrapping_times=bootstrapping_times, random_seed=random_seed)

    print(f'stratified bootstrap of the |dIS|-weighted error matrices ({bootstrapping_times} replicates)...')
    dict_area_bootstrap, dict_area_select = bootstrap_area_error_rates(
        df_valid=df_valid, bootstrapping_times=bootstrapping_times, random_seed=random_seed + 1)

    # every adjusted quantity uses its own bootstrap replicate set
    dict_bootstrap_error_rate = {'pixel_count': dict_count_bootstrap,
                                 'is_area': dict_area_bootstrap}
    dict_sample_id_select = {'pixel_count': dict_count_select,
                             'is_area': dict_area_select}
    dict_adjustment = {'period_specific': ADJUSTMENT_PERIOD_SPECIFIC,
                       'stable': ADJUSTMENT_STABLE}
    dict_mapped_array = {'pixel_count': array_count_mapped,
                         'is_area': array_area_mapped}

    if not os.path.exists(PATH_BOOTSTRAPPING_FOLDER):
        os.makedirs(PATH_BOOTSTRAPPING_FOLDER, exist_ok=True)

    dict_df_bootstrap = {}
    for quantity_type in ('pixel_count', 'is_area'):
        for adjustment_label in ('period_specific', 'stable'):
            quantity_key = f'{quantity_type}_adjusted_{adjustment_label}'

            array_bootstrap = propagate_error_rate_bootstrap(
                array_stratum=dict_mapped_array[quantity_type],
                dict_bootstrap_error_rate=dict_bootstrap_error_rate[quantity_type],
                array_year_1=array_year_1,
                adjustment=dict_adjustment[adjustment_label])

            df_bootstrap = summarize_bootstrap(array_value=array_bootstrap,
                                               array_year_1=array_year_1)

            # append the resampled sample_id of every replicate for reproduction
            df_output = df_bootstrap.copy()
            if adjustment_label == 'period_specific':
                df_output['sample_id_select_pre_2008'] = format_sample_id_select(
                    dict_sample_id_select[quantity_type]['pre_2008'])
                df_output['sample_id_select_post_2008'] = format_sample_id_select(
                    dict_sample_id_select[quantity_type]['post_2008'])
            else:
                df_output['sample_id_select_full_period'] = format_sample_id_select(
                    dict_sample_id_select[quantity_type]['full_period'])

            output_filename = join(PATH_BOOTSTRAPPING_FOLDER,
                                   f'{quantity_key}_bootstrapping_{bootstrapping_times}.csv')
            df_output.to_csv(output_filename, index=False)
            dict_df_bootstrap[quantity_key] = df_bootstrap
            print(f'bootstrapping results saved to: {output_filename}')

    if list(dict_df_bootstrap) != LIST_BOOTSTRAP_QUANTITY_KEY:
        raise ValueError('unexpected bootstrap quantity keys')

    # Table S16 with the 95% confidence intervals in brackets
    print_table_s16(df_summary_point=df_summary_point,
                    dict_df_bootstrap=dict_df_bootstrap,
                    bootstrapping_times=bootstrapping_times)
