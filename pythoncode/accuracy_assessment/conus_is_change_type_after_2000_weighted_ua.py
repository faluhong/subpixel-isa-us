"""
    magnitude-weighted (mapped %ISA change) user's accuracy of the CONUS IS change type map, 2000-2020

    The weight of each sample unit is the mapped IS area change of that unit, i.e. the absolute mapped
    %ISA change times the sampling design weight of the stratum the unit was sampled from:

        weight_i = |dIS_i| * N_h / n_h     (h = original 7-class stratum of sample i)

    where |dIS_i| = |isp_year_2 - isp_year_1| (percentage points) and N_h / n_h is the number of pixels
    represented by one sample of stratum h. The magnitude-weighted user's accuracy of one class is therefore
    an area-weighted ratio estimator:

        UA_area = sum(weight_i * 1(reference is the same class)) / sum(weight_i)
                  over the samples mapped as that class

    The design weight N_h / n_h is needed for a merged class (e.g. 'IS change' combining expansion,
    intensification, decline and reversal) because the strata merged into the class have very different
    sampling intensities; within a single stratum (e.g. 'IS expansion') N_h / n_h is constant and cancels.

    The absolute value is used because a class such as 'IS change' or 'Other' contains both growth and decline
    strata, so the signed mapped change would cancel growth against decline and could push the ratio above 1.
    The magnitude measures the area that changed, regardless of the direction of the change.

    The count-based accuracy (every sample unit weighted equally) and the N_h weighted accuracy
    (the standard stratified estimator, where N_h is the census pixel count of stratum h) are reported
    together with the magnitude-weighted one.

    Three sections are reported, following conus_is_change_pre_post_2008.py:
    (1) all:      year_1 from 2000 to 2019
    (2) pre_2008: year_1 from 2000 to 2007
    (3) post_2008: year_1 from 2008 to 2019

    Three strata systems are reported for each section:
    (1) {'1': 'IS expansion', '2': 'IS intensification', '3': 'Other'}
    (2) {'1': 'No IS change', '2': 'IS change'}
    (3) {'1': 'IS growth', '2': 'Other'}          (IS growth = IS expansion + IS intensification)

    The criterion of a correct detection is "reference class == mapped class" within the strata system used.

    The script also reports:
    - the mean / median signed mapped %ISA change of the correctly detected samples and of the samples whose
      reference label disagrees with the mapped one;
    - the annual intensification share after propagating the error rates of the sample to the mapped pixels
      (pooled error rates over 2000-2020, annual census pixel counts N_{h,t}).

    No bootstrap / confidence interval is calculated here.

    All inputs are read from the data folders of this code_for_publication project (results/accuracy_assessment
    and results/isp_change_stats); the script does not write any spreadsheet or figure file, it only displays
    the report table with plt.show().
"""

import sys
import warnings
from os.path import join, dirname, abspath

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# the project root is derived from the location of this file so that the script can be run from anywhere
rootpath = abspath(join(dirname(abspath(__file__)), '..', '..'))
path_pythoncode = join(rootpath, 'pythoncode')
sys.path.append(path_pythoncode)

from accuracy_assessment.utils_conus_is_pct_change_type_assessment import get_weight_for_whole_conus_is_change_type

from accuracy_assessment.conus_is_change_type_after_2000_accuracy import get_map_reference_label_based_on_match_flag

from accuracy_assessment.conus_is_change_type_after_2000_accuracy_strata_is_change import (
    merge_stratum_in_sample,
    report_strata_change_accuracy)

from accuracy_assessment.conus_is_change_type_after_2000_accuracy_strata_is_growth import (
    merge_stratum_in_sample_focus_on_is_expansion_intensification)


DICT_IS_CHANGE_TYPE = {'1': 'stable natural',
                       '2': 'stable IS',
                       '3': 'IS expansion',
                       '4': 'IS intensification',
                       '5': 'IS decline',
                       '6': 'IS reversal',
                       '7': 'surface modification'}

# aggregation used to separate "reference is another change type" from "reference is no change"
DICT_AGG_CHANGE = {'stable natural': 'No change',
                   'stable IS': 'No change',
                   'surface modification': 'No change',
                   'IS expansion': 'Change',
                   'IS intensification': 'Change',
                   'IS decline': 'Change',
                   'IS reversal': 'Change'}

# (tag, merged strata dict, merge function)
LIST_STRATA_SYSTEM = [
    ('exp_int',
     {'1': 'IS expansion', '2': 'IS intensification', '3': 'Other'},
     merge_stratum_in_sample_focus_on_is_expansion_intensification),
    ('nochange',
     {'1': 'No IS change', '2': 'IS change'},
     merge_stratum_in_sample),
    ('growth',
     {'1': 'IS growth', '2': 'Other'},
     None),  # merge_stratum_in_sample_focus_on_is_growth, defined below
]

# (section name, first year_1, last year_1)
LIST_SECTION = [('all', 2000, 2019),
                ('pre_2008', 2000, 2007),
                ('post_2008', 2008, 2019)]

# the mapped strata of the 'exp_int' system for which the dIS of the correctly / incorrectly detected
# samples is reported, split by the 7-class reference label
LIST_GROWTH_STRATUM = ['IS expansion', 'IS intensification']

# the mapped class of the other strata systems for which the dIS of the correctly / incorrectly detected
# samples is reported, split by the merged reference label
DICT_CLASS_FOR_GROUP_STATS = {'nochange': 'IS change',
                              'growth': 'IS growth'}

# the census pixel count columns of the annual IS change type count table, in the stratum order of DICT_IS_CHANGE_TYPE
LIST_COUNT_COLUMN = ['count_stable_natural',
                     'count_stable_is',
                     'count_is_expansion',
                     'count_is_intensification',
                     'count_is_decline',
                     'count_is_reversal',
                     'count_surface_modification']

# the section of the report table, in the column order of the report table
# pre_2008 covers year_1 2000-2007 (year_2 2001-2008), post_2008 covers year_1 2008-2019 (year_2 2009-2020)
DICT_SECTION_COLUMN = {'all': '2000\u20132020',
                       'pre_2008': '2000\u20132008',
                       'post_2008': '2009\u20132020'}

# values of Table S15 of the manuscript, used to verify the reproduced accuracy table (percent, one decimal)
DICT_TABLE_S15_EXPECTED = {
    "User's accuracy, IS area change": {'2000\u20132020': 61.1, '2000\u20132008': 67.5, '2009\u20132020': 55.1},
    "User's accuracy weighted by mapped %ISA change, IS area change":
        {'2000\u20132020': 81.9, '2000\u20132008': 83.6, '2009\u20132020': 80.1},
    "User's accuracy, IS expansion": {'2000\u20132020': 66.7, '2000\u20132008': 70.7, '2009\u20132020': 62.2},
    "User's accuracy weighted by mapped %ISA change, IS expansion":
        {'2000\u20132020': 78.4, '2000\u20132008': 78.3, '2009\u20132020': 78.6},
    "User's accuracy, IS intensification": {'2000\u20132020': 58.9, '2000\u20132008': 66.7, '2009\u20132020': 52.5},
    "User's accuracy weighted by mapped %ISA change, IS intensification":
        {'2000\u20132020': 62.4, '2000\u20132008': 67.6, '2009\u20132020': 58.6},
}

# (row label of the report table, strata system, class, column of accuracy_summary)
# the unweighted rows use the N_h weighted (standard stratified) user's accuracy
LIST_UA_TABLE_ROW = [
    ("User's accuracy, IS area change", 'nochange', 'IS change', 'UA_Nh_weighted'),
    ("User's accuracy weighted by mapped %ISA change, IS area change", 'nochange', 'IS change', 'UA_dIS_weighted'),
    ("User's accuracy, IS expansion", 'exp_int', 'IS expansion', 'UA_Nh_weighted'),
    ("User's accuracy weighted by mapped %ISA change, IS expansion", 'exp_int', 'IS expansion', 'UA_dIS_weighted'),
    ("User's accuracy, IS intensification", 'exp_int', 'IS intensification', 'UA_Nh_weighted'),
    ("User's accuracy weighted by mapped %ISA change, IS intensification", 'exp_int', 'IS intensification',
     'UA_dIS_weighted'),
]


def merge_stratum_in_sample_focus_on_is_growth(array_sample, dict_is_change_type_merge):
    """
        Get the new strata after merging the stratum in the sample

        IS growth: IS expansion (3), IS intensification (4)
        Other: stable natural (1), stable IS (2), IS decline (5), IS reversal (6), surface modification (7)

        :param array_sample: array of the original stratum label
        :param dict_is_change_type_merge: dict of the merged classes
        :return: array of the merged class label
    """

    # adjust the strata in the sample
    array_map_merge = array_sample.copy()
    array_map_merge = array_map_merge.astype(int)

    # Other: stable natural (1), stable IS (2), IS decline (5), IS reversal (6), surface modification (7)
    array_map_merge[np.isin(array_map_merge, [1, 2, 5, 6, 7])] = 11

    # IS growth: IS expansion (3), IS intensification (4)
    array_map_merge[np.isin(array_map_merge, [3, 4])] = 12

    # renumber the strata. 1: IS growth, 2: Other
    array_map_merge[array_map_merge == 11] = 2
    array_map_merge[array_map_merge == 12] = 1

    # define the categories to avoid missing categories in the confusion matrix
    categories = np.arange(1, len(dict_is_change_type_merge) + 1)

    array_map_merge = pd.Categorical(array_map_merge, categories=categories)

    return array_map_merge


# the 'growth' strata system uses the merge function defined above
LIST_STRATA_SYSTEM = [(tag, dict_merge, merge_stratum_in_sample_focus_on_is_growth if function_merge is None else function_merge)
                      for (tag, dict_merge, function_merge) in LIST_STRATA_SYSTEM]


def build_valid_sample_dataframe(df_interpretation_merge, dict_is_change_type):
    """
        Replicate the sample filter of prepare_evaluation_data so that the mapped %ISA change (dIS) stays
        aligned with the map / reference labels.

        prepare_evaluation_data only returns the filtered arrays and not the mask, so the mask is rebuilt
        here with the same rule: a sample is dropped when its mapped stratum or its reference label is not
        one of the classes of dict_is_change_type.

        :param df_interpretation_merge: map record merged with the interpretation record on sample_id
        :param dict_is_change_type: dict of the original (7-class) IS change type
        :return: dataframe of the valid samples, with map_code / ref_code / dIS / ref2 / correct_type columns
    """

    reverse_dict_is_change_type = {v: int(k) for k, v in dict_is_change_type.items()}

    array_map_code = np.array([reverse_dict_is_change_type.get(i, -999)
                               for i in df_interpretation_merge['stratum'].values])
    array_reference_code = np.array([reverse_dict_is_change_type.get(i, -999)
                                     for i in df_interpretation_merge['interpretation_is_change_type'].values])

    mask_exclude = (array_map_code == -999) | (array_reference_code == -999)

    df_valid = df_interpretation_merge[~mask_exclude].copy()
    df_valid['map_code'] = array_map_code[~mask_exclude]
    df_valid['ref_code'] = array_reference_code[~mask_exclude]

    # mapped %ISA change of the sample unit, in percentage points
    df_valid['dIS'] = df_valid['isp_year_2'].values.astype(float) - df_valid['isp_year_1'].values.astype(float)

    # reference label aggregated into 'Change' / 'No change'
    df_valid['ref2'] = df_valid['interpretation_is_change_type'].map(DICT_AGG_CHANGE)

    # the reference label is exactly the mapped stratum (7-class comparison)
    df_valid['correct_type'] = (df_valid['stratum'].values == df_valid['interpretation_is_change_type'].values)

    return df_valid


def get_count_based_accuracy(df_confusion_lc):
    """
        count-based (every sample unit weighted equally) user's and producer's accuracy

        :param df_confusion_lc: confusion matrix of the sample counts (rows: map, columns: reference)
        :return: (array of UA, array of PA)
    """

    array_count_matrix = df_confusion_lc.values.astype(float)
    array_row_total = array_count_matrix.sum(axis=1)
    array_col_total = array_count_matrix.sum(axis=0)

    array_ua = np.full(len(array_row_total), np.nan)
    array_pa = np.full(len(array_col_total), np.nan)

    for i in range(0, len(array_row_total)):
        if array_row_total[i] > 0:
            array_ua[i] = array_count_matrix[i, i] / array_row_total[i]
        if array_col_total[i] > 0:
            array_pa[i] = array_count_matrix[i, i] / array_col_total[i]

    return array_ua, array_pa


def get_dis_weighted_ua(array_dIS, array_design_weight, array_map_merge, array_reference_merge, class_index):
    """
        magnitude-weighted user's accuracy of one class, i.e. the proportion of the mapped IS area change of
        this class that is confirmed by the reference data

            UA_area = sum(N_h / n_h * |dIS| * 1(reference class == mapped class)) / sum(N_h / n_h * |dIS|)

        The samples mapped as this class are the units of the ratio. Each sample represents N_h / n_h pixels of
        its original sampling stratum h, so multiplying |dIS| by N_h / n_h converts the sample magnitude to the
        mapped IS area change represented by the sample.

        A class whose samples all have a zero mapped change (e.g. 'No IS change') has no area denominator
        and the weighted UA is not applicable.

        :param array_dIS: signed mapped %ISA change of each valid sample
        :param array_design_weight: sampling design weight N_h / n_h of each valid sample
        :param array_map_merge: merged map class of each valid sample
        :param array_reference_merge: merged reference class of each valid sample
        :param class_index: index (1-based) of the class
        :return: dict with UA_dIS_weighted, n_sample, sum_dIS, sum_abs_dIS, sum_weight, n_dIS_negative, n_dIS_zero
    """

    mask_class = (array_map_merge == class_index)
    n_sample = int(np.count_nonzero(mask_class))

    if n_sample == 0:
        return {'UA_dIS_weighted': np.nan, 'n_sample': 0, 'sum_dIS': np.nan,
                'sum_abs_dIS': np.nan, 'sum_weight': np.nan, 'n_dIS_negative': 0, 'n_dIS_zero': 0}

    array_dIS_class = array_dIS[mask_class]
    array_ok = (array_reference_merge[mask_class] == class_index)

    # the weight is the mapped IS area change magnitude represented by the sample, so growth and decline
    # do not cancel each other and the strata are combined according to their real mapped area
    array_weight = np.abs(array_dIS_class) * array_design_weight[mask_class]

    sum_dIS = float(np.sum(array_dIS_class))
    sum_abs_dIS = float(np.sum(np.abs(array_dIS_class)))
    sum_weight = float(np.sum(array_weight))
    n_negative = int(np.count_nonzero(array_dIS_class < 0))
    n_zero = int(np.count_nonzero(array_dIS_class == 0))

    if sum_weight <= 0:
        ua_dis = np.nan
    else:
        ua_dis = float(np.sum(array_weight * array_ok) / sum_weight)

    return {'UA_dIS_weighted': ua_dis, 'n_sample': n_sample, 'sum_dIS': sum_dIS,
            'sum_abs_dIS': sum_abs_dIS, 'sum_weight': sum_weight,
            'n_dIS_negative': n_negative, 'n_dIS_zero': n_zero}


def summarize_dis_groups(array_dIS, list_group):
    """
        mean and median signed mapped %ISA change of the samples of each group

        :param array_dIS: signed mapped %ISA change of the samples of interest
        :param list_group: list of (group name, boolean mask over array_dIS)
        :return: list of dict, one per group
    """

    list_row = []
    for group_name, mask_group in list_group:
        n_sample = int(np.count_nonzero(mask_group))
        list_row.append({'group': group_name,
                         'n': n_sample,
                         'mean_dIS': float(np.mean(array_dIS[mask_group])) if n_sample > 0 else np.nan,
                         'median_dIS': float(np.median(array_dIS[mask_group])) if n_sample > 0 else np.nan})

    return list_row


def get_yearly_intensification_share(df_valid, dict_is_change_type, data_flag, isp_folder,
                                     year_1_start=2000, year_1_end=2019):
    """
        annual intensification share after propagating the error rates of the reference sample to the mapped
        pixels of each stratum

            A_{c,t} = sum_h N_{h,t} * p_{h,c},    p_{h,c} = proportion of the samples of stratum h whose
                                                   reference label is class c
            share_t = A_{intensification,t} / (A_{intensification,t} + A_{expansion,t})

        The error rates p_{h,c} are estimated once from the whole 2000-2020 sample (pooled), so the difference
        between years comes only from the census pixel counts N_{h,t}. N_{h,t} is read directly from the annual
        count table because get_weight_for_whole_conus_is_change_type accumulates the years.

        :param df_valid: dataframe of the valid samples
        :param dict_is_change_type: dict of the original (7-class) IS change type
    :param data_flag: the data flag of the IS change type count table (kept for the call signature)
    :param isp_folder: the folder name of the IS change type count table (kept for the call signature)
    :param year_1_start: first year_1 of the annual count table
    :param year_1_end: last year_1 of the annual count table
    :return: dataframe with year_1, year_2, map_share, adj_share
    """

    list_stratum_name = list(dict_is_change_type.values())
    code_expansion = int([k for k, v in dict_is_change_type.items() if v == 'IS expansion'][0])
    code_intensification = int([k for k, v in dict_is_change_type.items() if v == 'IS intensification'][0])

    # the CONUS IS change type count CSV lives in the conus_level folder of the project results
    output_folder = join(rootpath, 'results', 'isp_change_stats', 'conus_level')
    df_count = pd.read_csv(join(output_folder, 'conus_is_change_type_count_with_sm.csv'))
    df_count = df_count[df_count['year_1'].between(year_1_start, year_1_end)].sort_values('year_1').copy()

    assert len(df_count) == (year_1_end - year_1_start + 1), 'unexpected number of years in the count table'
    assert list(df_count.columns[2:9]) == LIST_COUNT_COLUMN, 'unexpected column order in the count table'

    array_N = df_count[LIST_COUNT_COLUMN].values.astype(float)  # (n_year, 7)

    # error rates of each stratum, pooled over the whole sample
    array_p_expansion = np.array([np.mean(df_valid.loc[df_valid['stratum'] == h, 'ref_code'].values == code_expansion)
                                  for h in list_stratum_name])
    array_p_intensification = np.array([np.mean(df_valid.loc[df_valid['stratum'] == h, 'ref_code'].values == code_intensification)
                                        for h in list_stratum_name])

    assert not np.any(np.isnan(array_p_expansion)), 'a stratum has no sample, the error rate is undefined'
    assert not np.any(np.isnan(array_p_intensification)), 'a stratum has no sample, the error rate is undefined'

    array_TE = array_N @ array_p_expansion
    array_TI = array_N @ array_p_intensification

    array_share_adj = array_TI / (array_TI + array_TE)

    index_expansion = list_stratum_name.index('IS expansion')
    index_intensification = list_stratum_name.index('IS intensification')
    array_share_map = array_N[:, index_intensification] / (array_N[:, index_intensification] + array_N[:, index_expansion])

    df_share = pd.DataFrame({'year_1': df_count['year_1'].values,
                             'year_2': df_count['year_2'].values,
                             'map_share': array_share_map,
                             'adj_share': array_share_adj,
                             'TE': array_TE,
                             'TI': array_TI})

    return df_share


def build_ua_table(df_summary):
    """
        reshape accuracy_summary into the report table: one row per quantity, one column per period

        :param df_summary: the accuracy summary of all sections / strata systems / classes
        :return: dataframe with the columns Quantity, 2000-2020, 2000-2008, 2009-2020 (values in percent)
    """

    list_row = []
    for (label, strata_tag, class_name, column) in LIST_UA_TABLE_ROW:
        row = {'Quantity': label}
        for section_name, period_label in DICT_SECTION_COLUMN.items():
            df_select = df_summary[(df_summary['section'] == section_name) &
                                   (df_summary['strata_system'] == strata_tag) &
                                   (df_summary['class'] == class_name)]
            assert len(df_select) == 1, f'unexpected number of rows for {label} / {section_name}'
            row[period_label] = df_select.iloc[0][column] * 100
        list_row.append(row)

    return pd.DataFrame(list_row)


# def main():
if __name__ == '__main__':

    sample_folder = 'v3_conus_2000_2020'
    match_flag = 'exact_match'  # exact_match or buffer_match (buffer match means agreement based on three-year window)
    data_flag = 'conus_isp'
    isp_folder = 'individual_year_tile_post_processing_binary_is_ndvi015_sm'

    warnings.filterwarnings('ignore')
    np.set_printoptions(suppress=True)

    print(f'project root: {rootpath}')
    print(f'match_flag: {match_flag}')
    print(f'processing {sample_folder}')

    # all inputs are read from the data folders of this code_for_publication project
    path_sample = join(rootpath, 'results', 'accuracy_assessment', 'conus_is_change_type')

    # prepare the interpretation dataframe for analysis
    output_filename_map = join(path_sample, f'{sample_folder}_{isp_folder}_extract_output.xlsx')
    df_sample_map = pd.read_excel(output_filename_map, sheet_name='Sheet1')

    output_filename_interpretation = join(path_sample, f'{sample_folder}_sample_interpretation.xlsx')
    df_sample_interpretation = pd.read_excel(output_filename_interpretation, sheet_name='interpretation_record')

    # attach the interpretation record to the map record by sample_id
    # drop the empty interpretation column in the map record to avoid the _x/_y suffix after merging
    df_interpretation_merge = df_sample_map.drop(columns=['interpretation_is_change_type'], errors='ignore').merge(
        df_sample_interpretation[['sample_id', 'interpretation_is_change_type']],
        on='sample_id',
        how='left')

    # valid samples, with dIS aligned to the map / reference labels
    df_valid = build_valid_sample_dataframe(df_interpretation_merge=df_interpretation_merge,
                                            dict_is_change_type=DICT_IS_CHANGE_TYPE)

    print(f'number of samples: {len(df_interpretation_merge)} in total, {len(df_valid)} valid')

    # check that the rebuilt mask reproduces the output of prepare_evaluation_data
    (array_map_check, array_reference_check) = get_map_reference_label_based_on_match_flag(
        df_interpretation_merge=df_interpretation_merge,
        match_flag=match_flag,
        dict_is_change_type=DICT_IS_CHANGE_TYPE)

    assert len(array_map_check) == len(df_valid), 'the rebuilt sample mask does not match prepare_evaluation_data'
    assert np.all(np.asarray(array_map_check).astype(int) == df_valid['map_code'].values), \
        'the rebuilt map label does not match prepare_evaluation_data'
    assert np.all(np.asarray(array_reference_check).astype(int) == df_valid['ref_code'].values), \
        'the rebuilt reference label does not match prepare_evaluation_data'

    list_summary_row = []
    list_group_row = []

    for (section_name, year_1_start, year_1_end) in LIST_SECTION:

        print('=' * 80)
        print(f'section: {section_name} (year_1 from {year_1_start} to {year_1_end})')

        # the stratum pixel count of this section, accumulated over the years of this section
        (array_weight, array_count) = get_weight_for_whole_conus_is_change_type(
            array_target_year=np.arange(year_1_start, year_1_end + 2),
            data_flag=data_flag,
            isp_folder=isp_folder,
            rootpath_project_folder=rootpath)

        df_section = df_valid[df_valid['year_1'].between(year_1_start, year_1_end)].copy()
        print(f'number of valid samples: {len(df_section)}')

        (array_map_ori_strata, array_reference_ori_strata) = get_map_reference_label_based_on_match_flag(
            df_interpretation_merge=df_section,
            match_flag=match_flag,
            dict_is_change_type=DICT_IS_CHANGE_TYPE)

        array_map_ori_strata = np.asarray(array_map_ori_strata).astype(int)
        array_reference_ori_strata = np.asarray(array_reference_ori_strata).astype(int)

        array_dIS_section = df_section['dIS'].values.astype(float)
        array_correct_type_section = df_section['correct_type'].values
        array_no_change_section = (df_section['ref2'].values == 'No change')

        # sampling design weight N_h / n_h of each sample of this section, i.e. the number of pixels
        # represented by one sample of its original 7-class stratum
        array_design_weight_section = np.zeros(len(df_section), dtype=float)
        for stratum_code, stratum_name in DICT_IS_CHANGE_TYPE.items():
            mask_stratum_ori = (df_section['stratum'].values == stratum_name)
            n_stratum_sample = int(np.count_nonzero(mask_stratum_ori))
            if n_stratum_sample > 0:
                array_design_weight_section[mask_stratum_ori] = array_count[int(stratum_code) - 1] / n_stratum_sample

        for (strata_tag, dict_is_change_type_merge, function_merge) in LIST_STRATA_SYSTEM:

            print('-' * 80)
            print(f'strata system: {dict_is_change_type_merge}')

            array_map_merge = np.asarray(function_merge(array_sample=array_map_ori_strata,
                                                        dict_is_change_type_merge=dict_is_change_type_merge)).astype(int)

            array_reference_merge = np.asarray(function_merge(array_sample=array_reference_ori_strata,
                                                              dict_is_change_type_merge=dict_is_change_type_merge)).astype(int)

            # N_h weighted (standard stratified) accuracy
            (df_sample,
             df_confusion_lc,
             df_err_adjust_strata_change) = report_strata_change_accuracy(array_ori_strata=array_map_ori_strata,
                                                                          array_new_map=array_map_merge,
                                                                          array_new_reference=array_reference_merge,
                                                                          list_count_original_stata=array_count,
                                                                          dict_is_change_type_merge=dict_is_change_type_merge,
                                                                          dict_is_change_type=DICT_IS_CHANGE_TYPE)

            # count-based accuracy
            (array_ua_count, array_pa_count) = get_count_based_accuracy(df_confusion_lc)

            for i, class_name in enumerate(dict_is_change_type_merge.values()):

                dict_dis = get_dis_weighted_ua(array_dIS=array_dIS_section,
                                               array_design_weight=array_design_weight_section,
                                               array_map_merge=array_map_merge,
                                               array_reference_merge=array_reference_merge,
                                               class_index=i + 1)

                ua_nh = float(df_err_adjust_strata_change.loc[i + 1, 'UA'])
                pa_nh = float(df_err_adjust_strata_change.loc['PA', i + 1])

                list_summary_row.append({'section': section_name,
                                         'strata_system': strata_tag,
                                         'class': class_name,
                                         'n_sample': dict_dis['n_sample'],
                                         'UA_dIS_weighted': dict_dis['UA_dIS_weighted'],
                                         'UA_count': array_ua_count[i],
                                         'UA_Nh_weighted': ua_nh,
                                         'PA_count': array_pa_count[i],
                                         'PA_Nh_weighted': pa_nh,
                                         'sum_dIS': dict_dis['sum_dIS'],
                                         'sum_abs_dIS': dict_dis['sum_abs_dIS'],
                                         'sum_weight': dict_dis['sum_weight'],
                                         'n_dIS_negative': dict_dis['n_dIS_negative'],
                                         'n_dIS_zero': dict_dis['n_dIS_zero']})

                print(f"  {class_name}: n={dict_dis['n_sample']}  "
                      f"(dIS < 0: {dict_dis['n_dIS_negative']}, dIS == 0: {dict_dis['n_dIS_zero']})")
                if np.isnan(dict_dis['UA_dIS_weighted']):
                    print(f"    dIS-weighted UA: not applicable (sum of |dIS| = {dict_dis['sum_abs_dIS']:.1f})")
                else:
                    print(f"    dIS-weighted UA: {dict_dis['UA_dIS_weighted']:.4f}")
                print(f'    count-based  UA: {array_ua_count[i]:.4f}   count-based  PA: {array_pa_count[i]:.4f}')
                print(f'    N_h weighted UA: {ua_nh:.4f}   N_h weighted PA: {pa_nh:.4f}')

            # mapped %ISA change of the correctly / incorrectly detected samples
            if strata_tag == 'exp_int':
                # the two growth strata, split by the 7-class reference label
                for stratum_name in LIST_GROWTH_STRATUM:
                    mask_stratum = (df_section['stratum'].values == stratum_name)
                    list_group = [('correct type (reference is the mapped stratum)',
                                   array_correct_type_section[mask_stratum]),
                                  ('wrong type (reference is another change type)',
                                   (~array_correct_type_section & ~array_no_change_section)[mask_stratum]),
                                  ('reference is no change',
                                   array_no_change_section[mask_stratum]),
                                  ('all disagreements (wrong type + no change)',
                                   (~array_correct_type_section)[mask_stratum])]

                    for row in summarize_dis_groups(array_dIS=array_dIS_section[mask_stratum], list_group=list_group):
                        row.update({'section': section_name, 'strata_system': strata_tag, 'stratum': stratum_name})
                        list_group_row.append(row)

            else:
                # the mapped class of interest, split by the merged reference label
                class_name_report = DICT_CLASS_FOR_GROUP_STATS[strata_tag]
                class_index_report = int([k for k, v in dict_is_change_type_merge.items()
                                          if v == class_name_report][0])
                mask_class = (array_map_merge == class_index_report)
                array_correct = (array_reference_merge[mask_class] == class_index_report)

                list_group = [(f'correct (reference is {class_name_report})', array_correct),
                              ('wrong (reference is another class)', ~array_correct)]

                for row in summarize_dis_groups(array_dIS=array_dIS_section[mask_class], list_group=list_group):
                    row.update({'section': section_name, 'strata_system': strata_tag, 'stratum': class_name_report})
                    list_group_row.append(row)

    # print the dIS group statistics of the whole-period sample
    print('=' * 80)
    print('signed mapped %ISA change (percentage points) by reference label, section all:')
    for row in list_group_row:
        if row['section'] != 'all':
            continue
        print(f"  [{row['strata_system']:<8}] {row['stratum']:<20} {row['group']:<48} "
              f"n={row['n']:>3d}  mean={row['mean_dIS']:.1f}  median={row['median_dIS']:.1f}")

    # annual intensification share after error propagation
    print('=' * 80)
    print('annual intensification share after propagating the pooled error rates to the mapped pixels')

    df_share = get_yearly_intensification_share(df_valid=df_valid,
                                                dict_is_change_type=DICT_IS_CHANGE_TYPE,
                                                data_flag=data_flag,
                                                isp_folder=isp_folder,
                                                year_1_start=2000,
                                                year_1_end=2019)

    for _, row in df_share.iterrows():
        print(f"  {int(row['year_2'])}: map share {row['map_share'] * 100:.2f}%   "
              f"adjusted share {row['adj_share'] * 100:.2f}%")

    for year_2_target in [2008, 2020]:
        row = df_share[df_share['year_2'] == year_2_target].iloc[0]
        print(f"  --> {year_2_target}: map {row['map_share'] * 100:.2f}%, adjusted {row['adj_share'] * 100:.2f}%")

    # build and display the report table, no spreadsheet or figure file is written
    df_summary = pd.DataFrame(list_summary_row)
    df_ua_table = build_ua_table(df_summary=df_summary)

    print('=' * 80)
    print("user's accuracy report table (percent):")
    print(df_ua_table.to_string(index=False, float_format=lambda x: f'{x:.1f}'))

