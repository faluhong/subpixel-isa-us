"""
    compare the user's and producer's accuracy and the error-adjusted IS area change of the CONUS IS change type map
    between the pre-2008 and post-2008 sections (Table S14)

    The IS change sample is split into two sections based on the year_1 of the sample:
    (1) pre_2008: year_1 from 2000 to 2007 (change interval 2000–2008)
    (2) post_2008: year_1 from 2008 to 2019 (change interval 2009–2020)

    Each section is treated as a stratified random sample. The strata area of each section comes from
    the IS change type count of the years belonging to that section.

    Two strata systems are used:
    (1) {'1': 'No IS change', '2': 'IS change'}                          -> IS area change
    (2) {'1': 'IS expansion', '2': 'IS intensification', '3': 'Other'}   -> IS expansion / IS intensification

    All inputs are read from the data folders of this project
    (results/accuracy_assessment/conus_is_change_type and results/isp_change_stats/conus_level).
    Only the period_accuracy_report dataframe is produced and printed; no csv / xlsx file is written.
"""

import io
import warnings
import contextlib
from os.path import join, dirname, abspath
import sys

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

# (section name, first year_1, last year_1) of the sample
LIST_SECTION = [('pre_2008', 2000, 2007),
                ('post_2008', 2008, 2019)]

# (section name, change interval label) of the report table columns
LIST_SECTION_COLUMN = [('pre_2008', '2000\u20132008'),
                       ('post_2008', '2009\u20132020')]

# (tag, merged strata dict, merge function, original stratum index of each merged class)
LIST_STRATA_SYSTEM = [
    ('no_is_change',
     {'1': 'No IS change', '2': 'IS change'},
     merge_stratum_in_sample,
     [[0, 1, 6], [2, 3, 4, 5]]),
    ('is_expansion_intensification',
     {'1': 'IS expansion', '2': 'IS intensification', '3': 'Other'},
     merge_stratum_in_sample_focus_on_is_expansion_intensification,
     [[2], [3], [0, 1, 4, 5, 6]]),
]

# (reported change type, strata system tag, class name in the merged strata system)
LIST_REPORT_TARGET = [
    ('IS area change', 'no_is_change', 'IS change'),
    ('IS expansion', 'is_expansion_intensification', 'IS expansion'),
    ('IS intensification', 'is_expansion_intensification', 'IS intensification'),
]


def period_accuracy_report(dict_section_result):
    """
        build the accuracy and error-adjusted area table for the pre-2008 and post-2008 sections

        For each of IS area change, IS expansion and IS intensification, the table reports the mapped and
        reference IS area (mean annual percentage of the CONUS area), their map-to-reference ratio, and
        the user's accuracy (UA) and producer's accuracy (PA) with their 95% confidence interval half width.

        :param dict_section_result: dict of section name -> dict of strata system tag -> dict with
                                    'df_err_adjust' (area-adjusted matrix), 'array_weight' (mapped area
                                    proportion of each merged class) and 'dict_class' (class description)
        :return: dataframe of the report table with the rows as the accuracy / area estimates and
                 the columns 2000–2008 and 2009–2020
    """

    dict_column = {}

    for (section_name, section_label) in LIST_SECTION_COLUMN:
        list_value = []
        for (target_name, strata_tag, class_name) in LIST_REPORT_TARGET:
            dict_strata = dict_section_result[section_name][strata_tag]
            df_err_adjust = dict_strata['df_err_adjust']
            array_weight = dict_strata['array_weight']

            # 1-based class index (the index of df_err_adjust) of the reported class
            class_index = int([k for k, v in dict_strata['dict_class'].items() if v == class_name][0])
            i = class_index - 1

            # mapped and reference IS area, mean annual percentage of the CONUS area
            mapped_area = float(array_weight[i]) * 100
            reference_area = float(df_err_adjust.loc['total', class_index]) * 100

            # map-to-reference ratio from the reported (4-decimal) area estimates
            ratio = round(mapped_area, 4) / round(reference_area, 4)

            # user's accuracy and producer's accuracy, with the 95% confidence interval half width (%)
            ua = float(df_err_adjust.loc[class_index, 'UA']) * 100
            ua_ci = float(df_err_adjust.loc[class_index, 'UA_uncertainty']) * 100
            pa = float(df_err_adjust.loc['PA', class_index]) * 100
            pa_ci = float(df_err_adjust.loc['PA_uncertainty', class_index]) * 100

            list_value.extend([f'{mapped_area:.4f}',
                               f'{reference_area:.4f}',
                               f'{ratio:.2f}',
                               f'{ua:.3f} \u00b1 {ua_ci:.3f}',
                               f'{pa:.3f} \u00b1 {pa_ci:.3f}'])

        dict_column[section_label] = list_value

    list_index = []
    for (target_name, _, _) in LIST_REPORT_TARGET:
        list_index.extend([f'Mapped {target_name}',
                           f'Reference {target_name}',
                           'Map-to-reference ratio',
                           f"User's accuracy, {target_name} (%)",
                           f"Producer's accuracy, {target_name} (%)"])

    df_report = pd.DataFrame(dict_column, index=list_index)
    df_report.index.name = 'Accuracy / Area estimates'

    return df_report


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

    dict_section_result = {}

    for (section_name, year_1_start, year_1_end) in LIST_SECTION:

        # the stratum count of this section, accumulated over the years of this section
        (_, array_count) = get_weight_for_whole_conus_is_change_type(
            array_target_year=np.arange(year_1_start, year_1_end + 2),
            rootpath_project_folder=rootpath)

        df_section = df_interpretation_merge[df_interpretation_merge['year_1'].between(year_1_start, year_1_end)].copy()

        (array_map_ori_strata, array_reference_ori_strata) = get_map_reference_label_based_on_match_flag(
            df_interpretation_merge=df_section,
            match_flag=match_flag,
            dict_is_change_type=DICT_IS_CHANGE_TYPE)

        array_map_ori_strata = np.asarray(array_map_ori_strata).astype(int)
        array_reference_ori_strata = np.asarray(array_reference_ori_strata).astype(int)

        dict_strata_result = {}

        for (strata_tag, dict_is_change_type_merge, function_merge, list_group_index) in LIST_STRATA_SYSTEM:

            array_map_merge = function_merge(array_sample=array_map_ori_strata,
                                             dict_is_change_type_merge=dict_is_change_type_merge)
            array_reference_merge = function_merge(array_sample=array_reference_ori_strata,
                                                   dict_is_change_type_merge=dict_is_change_type_merge)

            # strata-change accuracy; silence the intermediate prints of the helper
            with contextlib.redirect_stdout(io.StringIO()):
                (_, _, df_err_adjust_strata_change) = report_strata_change_accuracy(
                    array_ori_strata=array_map_ori_strata,
                    array_new_map=array_map_merge,
                    array_new_reference=array_reference_merge,
                    list_count_original_stata=array_count,
                    dict_is_change_type_merge=dict_is_change_type_merge,
                    dict_is_change_type=DICT_IS_CHANGE_TYPE)

            # adjust the count and weight for the merged strata: the count is accumulated over the years
            # of this section, so the weight is the mean annual proportion of the CONUS area
            array_count_merge = np.array([np.sum(array_count[group]) for group in list_group_index], dtype=float)
            array_weight_merge = array_count_merge / np.nansum(array_count_merge)

            dict_strata_result[strata_tag] = {'df_err_adjust': df_err_adjust_strata_change,
                                              'array_weight': array_weight_merge,
                                              'dict_class': dict_is_change_type_merge}

        dict_section_result[section_name] = dict_strata_result

    # build and print the report table, no csv / xlsx file is written
    df_report = period_accuracy_report(dict_section_result=dict_section_result)

    print('Accuracy and error-adjusted estimates of IS area change (Table S14):')
    print(df_report.to_string())
