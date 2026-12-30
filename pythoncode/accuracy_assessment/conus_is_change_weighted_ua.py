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

    All inputs are read from the data folders of this code_for_publication project (results/accuracy_assessment
    and results/isp_change_stats). Only the ua_table dataframe is produced and printed; no csv / xlsx file is
    written.
"""

import sys
import io
import warnings
import contextlib
from os.path import join, dirname, abspath

import numpy as np
import pandas as pd

# the project root is derived from the location of this file so that the script can be run from anywhere
rootpath = abspath(join(dirname(abspath(__file__)), '..', '..'))
path_pythoncode = join(rootpath, 'pythoncode')
sys.path.append(path_pythoncode)

from accuracy_assessment.utils_conus_is_pct_change_type_assessment import get_weight_for_whole_conus_is_change_type

from accuracy_assessment.conus_is_change_accuracy import get_map_reference_label_based_on_match_flag

from accuracy_assessment.conus_is_change_accuracy_strata_is_change import (merge_stratum_in_sample,
                                                                           report_strata_change_accuracy)

from accuracy_assessment.conus_is_change_accuracy_strata_is_growth import (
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
LIST_SECTION = [('full_period', 2000, 2019),
                ('pre_2008', 2000, 2007),
                ('post_2008', 2008, 2019)]

# the section of the report table, in the column order of the report table
# pre_2008 covers year_1 2000-2007 (year_2 2001-2008), post_2008 covers year_1 2008-2019 (year_2 2009-2020)
DICT_SECTION_COLUMN = {'full_period': '2000\u20132020',
                       'pre_2008': '2000\u20132008',
                       'post_2008': '2009\u20132020'}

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
    isp_folder = 'individual_year_tile_post_processing_binary_is_ndvi015_sm'

    warnings.filterwarnings('ignore')
    np.set_printoptions(suppress=True)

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

    for (section_name, year_1_start, year_1_end) in LIST_SECTION:

        # the stratum pixel count of this section, accumulated over the years of this section
        (array_weight, array_count) = get_weight_for_whole_conus_is_change_type(
            array_target_year=np.arange(year_1_start, year_1_end + 2),
            rootpath_project_folder=rootpath)

        df_section = df_valid[df_valid['year_1'].between(year_1_start, year_1_end)].copy()

        (array_map_ori_strata, array_reference_ori_strata) = get_map_reference_label_based_on_match_flag(
            df_interpretation_merge=df_section,
            match_flag=match_flag,
            dict_is_change_type=DICT_IS_CHANGE_TYPE)

        array_map_ori_strata = np.asarray(array_map_ori_strata).astype(int)
        array_reference_ori_strata = np.asarray(array_reference_ori_strata).astype(int)

        array_dIS_section = df_section['dIS'].values.astype(float)

        # sampling design weight N_h / n_h of each sample of this section, i.e. the number of pixels
        # represented by one sample of its original 7-class stratum
        array_design_weight_section = np.zeros(len(df_section), dtype=float)
        for stratum_code, stratum_name in DICT_IS_CHANGE_TYPE.items():
            mask_stratum_ori = (df_section['stratum'].values == stratum_name)
            n_stratum_sample = int(np.count_nonzero(mask_stratum_ori))
            if n_stratum_sample > 0:
                array_design_weight_section[mask_stratum_ori] = array_count[int(stratum_code) - 1] / n_stratum_sample

        for (strata_tag, dict_is_change_type_merge, function_merge) in LIST_STRATA_SYSTEM:

            array_map_merge = np.asarray(function_merge(array_sample=array_map_ori_strata,
                                                        dict_is_change_type_merge=dict_is_change_type_merge)).astype(int)

            array_reference_merge = np.asarray(function_merge(array_sample=array_reference_ori_strata,
                                                              dict_is_change_type_merge=dict_is_change_type_merge)).astype(int)

            # N_h weighted (standard stratified) accuracy; silence the intermediate prints of the helper
            with contextlib.redirect_stdout(io.StringIO()):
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

    # build and print the report table, no csv / xlsx file is written
    df_summary = pd.DataFrame(list_summary_row)
    ua_table = build_ua_table(df_summary=df_summary)

    print("user's accuracy report table (percent):")
    print(ua_table.to_string(index=False, float_format=lambda x: f'{x:.1f}'))
