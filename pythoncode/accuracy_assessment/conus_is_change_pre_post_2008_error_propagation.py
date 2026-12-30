"""
    Propagate the 7-strata IS change-type errors to the CONUS net IS growth and its intensification share (Table S16).

    Two types of quantities are adjusted
    ------------------------------------
    (1) Pixel counts
        The error matrix is the count-based confusion matrix of a sample section,
        normalized by row to P(ref = c | map = h). It propagates to the annual census
        pixel counts of the 7 mapped strata:

            A_count[c, t] = sum_h N[h, t] * P_s(h, c)

        This accounts for both commission and omission errors.

    (2) IS area change (mapped %ISA-change magnitude)
        The error matrix is weighted by the absolute mapped %ISA change of each sample,
        Q_s(h, c) = sum(|dIS| for map=h, ref=c) / sum(|dIS| for map=h), and propagates
        to the annual mapped IS-change area of the 7 strata:

            A_area[c, t] = sum_h M[h, t] * Q_s(h, c)

        Omitted changes have no mapped magnitude, and we did not estimate that.
        The area adjustment accounts for commission errors only, as in Table S16.

    Error sections and adjustment schemes
    -------------------------------------
    Samples are split by year_1:
        full_period : year_1 2000-2019 (interval 2000-2020), used as stable errors
        pre_2008    : year_1 2000-2007 (interval 2000-2008)
        post_2008   : year_1 2008-2019 (interval 2009-2020)

    Two adjustment outputs are reported:
        stable_period   : every year uses the full_period error matrix
        period_specific : year_1 <= 2007 uses pre_2008, otherwise post_2008

    Metrics
    -------
    net IS growth = expansion + intensification - decline - reversal

    reduction (%) = (mean net growth 2008-2011 / mean net growth 2005-2008 - 1) * 100
    recovery  (%) = mean net growth 2017-2020 / mean net growth 2005-2008 * 100

    intensification share = intensification / (expansion + intensification) * 100
    Window shares aggregate the areas / counts within the window before dividing.
    Yearly shares are also reported for all six quantity columns.

    All inputs are read from this project folder. No csv / xlsx file is written; only
    the summary and yearly share tables are printed.
"""

import sys
import warnings
from os.path import join, dirname, abspath

import numpy as np
import pandas as pd

# the project root is derived from the location of this file so that the script can be run from anywhere
rootpath = abspath(join(dirname(abspath(__file__)), '..', '..'))
path_pythoncode = join(rootpath, 'pythoncode')
sys.path.append(path_pythoncode)

# the original 7-strata IS change type
DICT_IS_CHANGE_TYPE = {'1': 'stable natural',
                       '2': 'stable IS',
                       '3': 'IS expansion',
                       '4': 'IS intensification',
                       '5': 'IS decline',
                       '6': 'IS reversal',
                       '7': 'surface modification'}

# the census pixel count columns of the annual count table, in the stratum order of DICT_IS_CHANGE_TYPE
LIST_COUNT_COLUMN = ['count_stable_natural',
                     'count_stable_is',
                     'count_is_expansion',
                     'count_is_intensification',
                     'count_is_decline',
                     'count_is_reversal',
                     'count_surface_modification']

# the mapped IS-change area columns of the annual area table, in the same stratum order
LIST_AREA_CHANGE_COLUMN = ['area_is_expansion',
                           'area_is_intensification',
                           'area_is_decline',
                           'area_is_reversal']

# (section name, first year_1, last year_1)
LIST_SECTION = [('full_period', 2000, 2019),
                ('pre_2008', 2000, 2007),
                ('post_2008', 2008, 2019)]

SECTION_STABLE = 'full_period'
ADJUSTMENT_STABLE = 'stable_period'
ADJUSTMENT_PERIOD_SPECIFIC = 'period_specific'

# (window label, list of year_1 of the window)
LIST_WINDOW = [('2005-2008', [2005, 2006, 2007]),
               ('2008-2011', [2008, 2009, 2010]),
               ('2017-2020', [2017, 2018, 2019])]

# 0-based index of the strata used for the reduction / recovery metrics
INDEX_EXPANSION = 2
INDEX_INTENSIFICATION = 3
INDEX_DECLINE = 4
INDEX_REVERSAL = 5

# the metrics for which reduction / recovery can be computed
# each metric is (list of the 0-based stratum index to add, list of the stratum index to subtract)
DICT_METRIC = {
    # net IS change: growth minus losses
    'net_is_change': ([INDEX_EXPANSION, INDEX_INTENSIFICATION], [INDEX_DECLINE, INDEX_REVERSAL]),
    # gross IS change: growth plus losses
    'is_change': ([INDEX_EXPANSION, INDEX_INTENSIFICATION, INDEX_DECLINE, INDEX_REVERSAL], []),
    # IS growth only: expansion + intensification
    'is_growth': ([INDEX_EXPANSION, INDEX_INTENSIFICATION], []),
}

# quantity key -> column label used in the summary table (same order as Table S16)
DICT_QUANTITY_LABEL = {
    'pixel_count_mapped': 'Pixel counts: mapped',
    'pixel_count_adjusted_period_specific': 'Pixel counts: adjusted, period-specific errors',
    'pixel_count_adjusted_stable': 'Pixel counts: adjusted, stable errors',
    'is_area_mapped': 'IS area: mapped',
    'is_area_adjusted_period_specific': 'IS area: adjusted, period-specific errors',
    'is_area_adjusted_stable': 'IS area: adjusted, stable errors',
}
LIST_QUANTITY_KEY = list(DICT_QUANTITY_LABEL.keys())

# input files of the code_for_publication project
PATH_SAMPLE_ROOT = join(rootpath, 'results', 'accuracy_assessment', 'conus_is_change_type')
PATH_COUNT_TABLE = join(rootpath, 'results', 'isp_change_stats', 'conus_level',
                        'conus_is_change_type_count_with_sm.csv')
PATH_AREA_TABLE = join(rootpath, 'results', 'isp_change_stats', 'conus_level',
                       'conus_is_area_change_adjust_cluster_1988_2020.csv')


def build_valid_sample_dataframe(sample_folder='v3_conus_2000_2020',
                                 isp_folder='individual_year_tile_post_processing_binary_is_ndvi015_sm',
                                 path_sample_folder=None):
    """
        Read the map record and the interpretation record, keep the samples whose mapped
        stratum and reference label are both one of the 7 classes, and attach the mapped
        %ISA change.

        :param sample_folder: folder-prefix name of the sample
        :param isp_folder: folder name of the IS change type product
        :param path_sample_folder: optional folder containing the two sample workbooks
        :return: dataframe with sample_id, year_1, year_2, map_code, ref_code, dIS, abs_dIS
    """

    if path_sample_folder is None:
        path_sample_folder = PATH_SAMPLE_ROOT

    df_sample_map = pd.read_excel(
        join(path_sample_folder, f'{sample_folder}_{isp_folder}_extract_output.xlsx'),
        sheet_name='Sheet1')
    df_sample_interpretation = pd.read_excel(
        join(path_sample_folder, f'{sample_folder}_sample_interpretation.xlsx'),
        sheet_name='interpretation_record')

    df_merge = df_sample_map.drop(columns=['interpretation_is_change_type'], errors='ignore').merge(
        df_sample_interpretation[['sample_id', 'interpretation_is_change_type']],
        on='sample_id',
        how='left')

    # map the stratum name and the reference label to the stratum code 1..7
    reverse_dict = {v: int(k) for k, v in DICT_IS_CHANGE_TYPE.items()}
    df_merge['map_code'] = [reverse_dict.get(i, -999) for i in df_merge['stratum'].values]
    df_merge['ref_code'] = [reverse_dict.get(i, -999)
                            for i in df_merge['interpretation_is_change_type'].values]

    # drop samples whose mapped stratum or reference label is not one of the 7 classes
    df_valid = df_merge[(df_merge['map_code'] != -999) & (df_merge['ref_code'] != -999)].copy()

    # mapped %ISA change of the sample unit, in percentage points
    df_valid['dIS'] = (df_valid['isp_year_2'].astype(float)
                       - df_valid['isp_year_1'].astype(float)).values
    df_valid['abs_dIS'] = np.abs(df_valid['dIS'].values)

    return df_valid[['sample_id', 'year_1', 'year_2', 'map_code', 'ref_code', 'dIS', 'abs_dIS']]


def get_stratum_error_rate(df_valid, year_1_start, year_1_end):
    """
        Count-based 7-strata error matrix of one section, normalized by row.

        P[map, ref] = proportion of samples mapped as 'map' whose reference label is 'ref'.
        Every row sums to 1. This propagates commission and omission errors to pixel counts.

        :param df_valid: dataframe of the valid samples
        :param year_1_start: first year_1 of the section
        :param year_1_end: last year_1 of the section
        :return: (7, 7) array of P(ref | map)
    """

    df_section = df_valid[df_valid['year_1'].between(year_1_start, year_1_end)]
    if df_section.empty:
        raise ValueError(f'no samples in section {year_1_start}-{year_1_end}')

    array_map = df_section['map_code'].to_numpy(dtype=int) - 1
    array_ref = df_section['ref_code'].to_numpy(dtype=int) - 1
    array_count = np.zeros((7, 7), dtype=float)
    np.add.at(array_count, (array_map, array_ref), 1.0)

    array_row_total = array_count.sum(axis=1, keepdims=True)
    if np.any(array_row_total == 0):
        raise ValueError(f'a stratum has no sample in section {year_1_start}-{year_1_end}')

    return array_count / array_row_total


def get_area_error_rate(df_valid, year_1_start, year_1_end):
    """
        Mapped-|dIS|-weighted 7-strata error matrix of one section, normalized by row.

        Q[map, ref] = sum(|dIS| of samples with map, ref) / sum(|dIS| of samples mapped as map).
        Rows of mapped stable strata are zero because their mapped dIS is zero. Thus omitted
        changes (mapped stable, reference change) have zero weight and the matrix only adjusts
        commission errors, matching the IS-area adjustment of Table S16.

        :param df_valid: dataframe of the valid samples, including abs_dIS
        :param year_1_start: first year_1 of the section
        :param year_1_end: last year_1 of the section
        :return: (7, 7) array of Q(ref | map), weighted by mapped %ISA-change magnitude
    """

    df_section = df_valid[df_valid['year_1'].between(year_1_start, year_1_end)]
    if df_section.empty:
        raise ValueError(f'no samples in section {year_1_start}-{year_1_end}')

    array_map = df_section['map_code'].to_numpy(dtype=int) - 1
    array_ref = df_section['ref_code'].to_numpy(dtype=int) - 1
    array_abs_dis = df_section['abs_dIS'].to_numpy(dtype=float)

    if not np.isfinite(array_abs_dis).all() or np.any(array_abs_dis < 0):
        raise ValueError('abs_dIS must be finite and non-negative')

    array_weight = np.zeros((7, 7), dtype=float)
    np.add.at(array_weight, (array_map, array_ref), array_abs_dis)

    array_row_total = array_weight.sum(axis=1)
    array_change_index = [INDEX_EXPANSION, INDEX_INTENSIFICATION, INDEX_DECLINE, INDEX_REVERSAL]
    if np.any(array_row_total[array_change_index] <= 0):
        raise ValueError(f'a change stratum has no mapped magnitude in section {year_1_start}-{year_1_end}')

    array_rate = np.zeros((7, 7), dtype=float)
    mask_nonzero = array_row_total > 0
    array_rate[mask_nonzero] = (array_weight[mask_nonzero]
                                / array_row_total[mask_nonzero, None])

    return array_rate


def build_error_rates(df_valid, list_section=LIST_SECTION):
    """
        Build the count-based and mapped-|dIS|-weighted error matrices of every section.

        :param df_valid: dataframe of the valid samples
        :param list_section: list of (section name, first year_1, last year_1)
        :return: (dict_count_error_rate, dict_area_error_rate)
    """

    dict_count_error_rate = {}
    dict_area_error_rate = {}
    for (section_name, year_1_start, year_1_end) in list_section:
        dict_count_error_rate[section_name] = get_stratum_error_rate(
            df_valid=df_valid, year_1_start=year_1_start, year_1_end=year_1_end)
        dict_area_error_rate[section_name] = get_area_error_rate(
            df_valid=df_valid, year_1_start=year_1_start, year_1_end=year_1_end)

    return dict_count_error_rate, dict_area_error_rate


def get_annual_pixel_count(year_1_start=2000, year_1_end=2019):
    """
        Annual census pixel count of each of the 7 strata.

        :param year_1_start: first year_1
        :param year_1_end: last year_1
        :return: dataframe with year_1, year_2 and the 7 count columns
    """

    df_count = pd.read_csv(PATH_COUNT_TABLE)
    df_count = df_count[df_count['year_1'].between(year_1_start, year_1_end)].sort_values('year_1').copy()

    assert len(df_count) == (year_1_end - year_1_start + 1), 'unexpected number of years in the count table'
    assert list(df_count.columns[2:9]) == LIST_COUNT_COLUMN, 'unexpected column order in the count table'

    return df_count


def get_annual_is_change_area(year_1_start=2000, year_1_end=2019):
    """
        Annual mapped IS-change area (m2) of expansion, intensification, decline and reversal.

        :param year_1_start: first year_1
        :param year_1_end: last year_1
        :return: dataframe with year_1, year_2 and the 4 mapped area columns
    """

    df_area = pd.read_csv(PATH_AREA_TABLE)
    df_area = df_area[df_area['year_1'].between(year_1_start, year_1_end)].sort_values('year_1').copy()

    assert len(df_area) == (year_1_end - year_1_start + 1), 'unexpected number of years in the area table'
    assert df_area['year_1'].is_unique, 'duplicated year_1 in the area table'

    return df_area[['year_1', 'year_2'] + LIST_AREA_CHANGE_COLUMN]


def get_section_name_for_year(year_1, list_section=LIST_SECTION):
    """
        Return the period-specific section containing one year_1.

        :param year_1: year_1 of the annual record
        :param list_section: list of (section name, first year_1, last year_1)
        :return: section name
    """

    for (section_name, year_1_start, year_1_end) in list_section:
        if section_name == SECTION_STABLE:
            continue
        if year_1_start <= year_1 <= year_1_end:
            return section_name

    raise ValueError(f'year_1 {year_1} is not covered by any period-specific section')


def get_error_rate_per_year(dict_error_rate, array_year_1, adjustment):
    """
        Select the error matrix used by each year for one adjustment scheme.

        :param dict_error_rate: dict of section name -> (7, 7) error matrix
        :param array_year_1: (n_year,) year_1 of each annual record
        :param adjustment: 'stable_period' or 'period_specific'
        :return: (n_year, 7, 7) array of error matrices
    """

    array_year_1 = np.asarray(array_year_1)
    if adjustment == ADJUSTMENT_STABLE:
        return np.repeat(dict_error_rate[SECTION_STABLE][None, :, :], len(array_year_1), axis=0)

    if adjustment == ADJUSTMENT_PERIOD_SPECIFIC:
        return np.stack([dict_error_rate[get_section_name_for_year(year_1)]
                         for year_1 in array_year_1], axis=0)

    raise ValueError(f'unknown adjustment: {adjustment}')


def propagate_error_rate(array_stratum, dict_error_rate, array_year_1, adjustment):
    """
        Propagate an annual (n_year, 7) stratum quantity through the error matrices.

            A[c, t] = sum_h X[h, t] * rate_t(h, c)

        For pixel counts X = census pixel counts and rate = P(ref | map).
        For IS area X = mapped IS-change area and rate = Q(ref | map), weighted by |dIS|.

        :param array_stratum: (n_year, 7) annual quantity of each mapped stratum
        :param dict_error_rate: dict of section name -> (7, 7) error matrix
        :param array_year_1: (n_year,) year_1 of each row
        :param adjustment: 'stable_period' or 'period_specific'
        :return: (n_year, 7) adjusted quantity of each reference class
    """

    array_stratum = np.asarray(array_stratum, dtype=float)
    array_year_1 = np.asarray(array_year_1)

    if array_stratum.ndim != 2 or array_stratum.shape[1] != 7:
        raise ValueError(f'array_stratum must have shape (n_year, 7), got {array_stratum.shape}')
    if len(array_year_1) != len(array_stratum):
        raise ValueError('array_year_1 and array_stratum must have the same length')

    array_error_rate = get_error_rate_per_year(dict_error_rate=dict_error_rate,
                                               array_year_1=array_year_1,
                                               adjustment=adjustment)

    # (n_year, 7) @ (n_year, 7, 7) -> (n_year, 7)
    return np.einsum('th,thc->tc', array_stratum, array_error_rate)


def get_metric_value(array_value, metric_tag='net_is_change'):
    """
        Linear IS-change metric of each row from a (..., 7) array.

        net_is_change : expansion + intensification - decline - reversal
        is_change     : expansion + intensification + decline + reversal
        is_growth     : expansion + intensification

        :param array_value: (..., 7) array of the 7 strata
        :param metric_tag: one of the keys of DICT_METRIC
        :return: (...) array of the metric value
    """

    (list_index_add, list_index_subtract) = DICT_METRIC[metric_tag]

    array_metric = array_value[..., list_index_add].sum(axis=-1)
    if len(list_index_subtract) > 0:
        array_metric = array_metric - array_value[..., list_index_subtract].sum(axis=-1)

    return array_metric


def get_net_growth(array_value):
    """
        Net IS growth = expansion + intensification - decline - reversal.

        :param array_value: (..., 7) array of pixel counts or IS-change areas
        :return: (...) array of net IS growth
    """

    return get_metric_value(array_value, metric_tag='net_is_change')


def calculate_intensification_share(array_value, mask_year=None):
    """
        Intensification share of IS growth, in percent.

        Without mask_year, compute the yearly share for every row. With mask_year, aggregate
        the selected rows first and compute the window share from the summed numerator and
        denominator (not the mean of yearly shares).

        :param array_value: (n_year, 7) array of pixel counts or IS-change areas
        :param mask_year: optional boolean mask of the rows belonging to a window
        :return: yearly share array, or a scalar window share (percent)
    """

    if mask_year is None:
        array_numerator = array_value[..., INDEX_INTENSIFICATION]
        array_denominator = (array_value[..., INDEX_INTENSIFICATION]
                             + array_value[..., INDEX_EXPANSION])
    else:
        array_numerator = array_value[mask_year, INDEX_INTENSIFICATION].sum()
        array_denominator = (array_value[mask_year, INDEX_INTENSIFICATION].sum()
                             + array_value[mask_year, INDEX_EXPANSION].sum())

    if np.any(np.asarray(array_denominator) == 0):
        raise ValueError('intensification share is undefined because expansion + intensification is zero')

    return array_numerator / array_denominator * 100


def build_quantity_arrays(df_count, df_area_change, dict_count_error_rate, dict_area_error_rate):
    """
        Build the six annual quantity arrays used by the summary and yearly tables.

        :param df_count: annual census pixel count dataframe
        :param df_area_change: annual mapped IS-change area dataframe
        :param dict_count_error_rate: dict of section name -> count-based P(ref | map)
        :param dict_area_error_rate: dict of section name -> |dIS|-weighted Q(ref | map)
        :return: dict of quantity key -> (n_year, 7) array
    """

    array_year_1_count = df_count['year_1'].to_numpy(dtype=int)
    array_year_1_area = df_area_change['year_1'].to_numpy(dtype=int)
    if not np.array_equal(array_year_1_count, array_year_1_area):
        raise ValueError('pixel-count and IS-area tables have different year_1 values')

    array_count = df_count[LIST_COUNT_COLUMN].to_numpy(dtype=float)

    # mapped IS-change area of the 7 strata; stable strata have zero mapped change magnitude
    array_area = np.zeros((len(df_area_change), 7), dtype=float)
    for stratum_index, column_name in zip(
            [INDEX_EXPANSION, INDEX_INTENSIFICATION, INDEX_DECLINE, INDEX_REVERSAL],
            LIST_AREA_CHANGE_COLUMN):
        array_area[:, stratum_index] = df_area_change[column_name].to_numpy(dtype=float)

    array_count_adjusted_period = propagate_error_rate(
        array_stratum=array_count,
        dict_error_rate=dict_count_error_rate,
        array_year_1=array_year_1_count,
        adjustment=ADJUSTMENT_PERIOD_SPECIFIC)
    array_count_adjusted_stable = propagate_error_rate(
        array_stratum=array_count,
        dict_error_rate=dict_count_error_rate,
        array_year_1=array_year_1_count,
        adjustment=ADJUSTMENT_STABLE)

    array_area_adjusted_period = propagate_error_rate(
        array_stratum=array_area,
        dict_error_rate=dict_area_error_rate,
        array_year_1=array_year_1_count,
        adjustment=ADJUSTMENT_PERIOD_SPECIFIC)
    array_area_adjusted_stable = propagate_error_rate(
        array_stratum=array_area,
        dict_error_rate=dict_area_error_rate,
        array_year_1=array_year_1_count,
        adjustment=ADJUSTMENT_STABLE)

    return {'pixel_count_mapped': array_count,
            'pixel_count_adjusted_period_specific': array_count_adjusted_period,
            'pixel_count_adjusted_stable': array_count_adjusted_stable,
            'is_area_mapped': array_area,
            'is_area_adjusted_period_specific': array_area_adjusted_period,
            'is_area_adjusted_stable': array_area_adjusted_stable}


def build_summary_table(array_year_1, dict_quantity):
    """
        Build the Table S16-style summary: reduction / recovery of net IS growth and the
        intensification share of the three windows, with one column per quantity.

        :param array_year_1: (n_year,) year_1 of each annual record
        :param dict_quantity: dict of quantity key -> (n_year, 7) array
        :return: dataframe with rows as quantities and columns as the six result columns
    """

    list_window_mask = [np.isin(array_year_1, years) for (_, years) in LIST_WINDOW]

    row_reduction = 'Reduction of net IS growth (%)'
    row_recovery = 'Recovery of net IS growth (%)'
    list_row_share = [f'Intensification share, {window_label} (%)'
                      for (window_label, _) in LIST_WINDOW]
    row_share_change = (f'Change in share, {LIST_WINDOW[0][0]} to {LIST_WINDOW[-1][0]} '
                        f'(percentage points)')
    list_row_label = [row_reduction, row_recovery] + list_row_share + [row_share_change]
    dict_row = {row_label: {} for row_label in list_row_label}

    for quantity_key in LIST_QUANTITY_KEY:
        array_quantity = dict_quantity[quantity_key]
        str_column = DICT_QUANTITY_LABEL[quantity_key]

        array_net_growth = get_net_growth(array_quantity)
        array_window_mean = np.array([array_net_growth[mask].mean() for mask in list_window_mask])

        dict_row[row_reduction][str_column] = (array_window_mean[1] / array_window_mean[0] - 1) * 100
        dict_row[row_recovery][str_column] = array_window_mean[2] / array_window_mean[0] * 100

        array_window_share = np.array([
            calculate_intensification_share(array_quantity, mask_year=mask)
            for mask in list_window_mask])
        for row_label, share_value in zip(list_row_share, array_window_share):
            dict_row[row_label][str_column] = share_value
        dict_row[row_share_change][str_column] = array_window_share[-1] - array_window_share[0]

    df_summary = pd.DataFrame(dict_row).T
    df_summary.index.name = 'Quantity'

    return df_summary


def build_yearly_share_table(array_year_1, array_year_2, dict_quantity):
    """
        Build the yearly intensification share table for all six quantities.

        :param array_year_1: (n_year,) year_1
        :param array_year_2: (n_year,) year_2
        :param dict_quantity: dict of quantity key -> (n_year, 7) array
        :return: dataframe with year_1, year_2 and six yearly share columns (percent)
    """

    dict_column = {'year_1': array_year_1,
                   'year_2': array_year_2}
    for quantity_key in LIST_QUANTITY_KEY:
        dict_column[quantity_key] = calculate_intensification_share(dict_quantity[quantity_key])

    return pd.DataFrame(dict_column)


def estimate_change_metrics(df_valid, df_count, df_area_change, list_section=LIST_SECTION):
    """
        Reusable in-memory estimator for the Table S16 metrics and yearly shares.

        There is no file reading or writing here. A bootstrap can resample df_valid and call
        this function repeatedly with the same df_count and df_area_change.

        :param df_valid: valid sample dataframe with year_1, map_code, ref_code and abs_dIS
        :param df_count: annual census pixel count dataframe
        :param df_area_change: annual mapped IS-change area dataframe
        :param list_section: list of (section name, first year_1, last year_1)
        :return: (df_summary, df_yearly_share)
    """

    dict_count_error_rate, dict_area_error_rate = build_error_rates(
        df_valid=df_valid, list_section=list_section)

    dict_quantity = build_quantity_arrays(
        df_count=df_count,
        df_area_change=df_area_change,
        dict_count_error_rate=dict_count_error_rate,
        dict_area_error_rate=dict_area_error_rate)

    array_year_1 = df_count['year_1'].to_numpy(dtype=int)
    array_year_2 = df_count['year_2'].to_numpy()

    df_summary = build_summary_table(array_year_1=array_year_1, dict_quantity=dict_quantity)
    df_yearly_share = build_yearly_share_table(array_year_1=array_year_1,
                                               array_year_2=array_year_2,
                                               dict_quantity=dict_quantity)

    return df_summary, df_yearly_share


# def main():
if __name__ == '__main__':

    sample_folder = 'v3_conus_2000_2020'
    isp_folder = 'individual_year_tile_post_processing_binary_is_ndvi015_sm'

    warnings.filterwarnings('ignore')

    df_valid = build_valid_sample_dataframe(sample_folder=sample_folder, isp_folder=isp_folder)
    print(f'number of valid samples: {len(df_valid)}')
    for (section_name, year_1_start, year_1_end) in LIST_SECTION:
        n_sample = int(df_valid['year_1'].between(year_1_start, year_1_end).sum())
        print(f'{section_name}: {n_sample} samples (year_1 {year_1_start}-{year_1_end})')

    df_count = get_annual_pixel_count(year_1_start=2000, year_1_end=2019)
    df_area_change = get_annual_is_change_area(year_1_start=2000, year_1_end=2019)

    # compute and print only; no csv / xlsx file is written
    df_summary, df_yearly_share = estimate_change_metrics(df_valid=df_valid,
                                                          df_count=df_count,
                                                          df_area_change=df_area_change)

    print('=' * 80)
    print('Summary of net IS growth reduction / recovery and intensification share (%):')
    print(df_summary.to_string(float_format=lambda x: f'{x:.1f}'))

    print('=' * 80)
    print('Yearly intensification share of IS growth (%):')
    print(df_yearly_share.to_string(index=False, float_format=lambda x: f'{x:.2f}'))




