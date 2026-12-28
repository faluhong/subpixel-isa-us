"""
    apply the strata change approach to report the accuracy of Annual NLCD IS change map

    Two accuracies are reported:
    (1) original 7 strata
    (2) merged 2 strata

    Data used (all stored in this repository):
    - results/accuracy_assessment/conus_is_change_type/v3_conus_2000_2020_annual_nlcd_extract_output.xlsx
    - results/accuracy_assessment/conus_is_change_type/v3_conus_2000_2020_sample_interpretation.xlsx
    - results/isp_change_stats/conus_level/conus_is_change_type_count_with_sm.csv (stratum pixel counts)
"""

import os
from os.path import join
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# locate the project root from this file, so the script works from any working directory
rootpath = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
path_pythoncode = join(rootpath, 'pythoncode')
if path_pythoncode not in sys.path:
    sys.path.append(path_pythoncode)

from accuracy_assessment.utils_good_practice_accuracy_assessment import (plot_df_confusion,
                                                                         get_adjusted_area_and_margin_of_error)

from accuracy_assessment.utils_conus_is_pct_change_type_assessment import (get_weight_for_whole_conus_is_change_type,
                                                                           prepare_evaluation_data)

from accuracy_assessment.conus_is_change_type_after_2000_accuracy_strata_is_change import (report_strata_change_accuracy,
                                                                                           merge_stratum_in_sample)


def prepare_nlcd_evaluation_dataframe(sample_folder, path_sample):
    """
        read the Annual NLCD extract output and the interpretation record, then merge them by sample_id
        (only the interpreted samples are kept, aligned to the interpretation record order)

        :param sample_folder: sample folder prefix, i.e., v3_conus_2000_2020
        :param path_sample: folder containing the extracted and interpreted sample tables
        :return: dataframe with map results and interpretation results
    """

    output_filename_interpretation = join(path_sample, f'{sample_folder}_sample_interpretation.xlsx')
    df_sample_interpretation = pd.read_excel(output_filename_interpretation, sheet_name='interpretation_record')

    output_filename_nlcd = join(path_sample, f'{sample_folder}_annual_nlcd_extract_output.xlsx')
    df_sample_annual_nlcd = pd.read_excel(output_filename_nlcd, sheet_name='Sheet1')

    # drop the empty placeholder column in the extract table before merging the interpretation result
    df_sample_annual_nlcd = df_sample_annual_nlcd.drop(columns=['interpretation_is_change_type'], errors='ignore')

    # align the map extract to the interpretation record through sample_id
    df_evaluation_ard = pd.merge(df_sample_interpretation[['sample_id']],
                                 df_sample_annual_nlcd,
                                 on='sample_id',
                                 how='inner')
    df_evaluation_ard['interpretation_is_change_type'] = df_sample_interpretation['interpretation_is_change_type'].values

    print(f'number of interpreted samples used for evaluation: {len(df_evaluation_ard)}')

    return df_evaluation_ard


# def main():
if __name__ == '__main__':

    warnings.filterwarnings('ignore')

    dict_is_change_type = {'1': 'stable natural',
                           '2': 'stable IS',
                           '3': 'IS expansion',
                           '4': 'IS intensification',
                           '5': 'IS decline',
                           '6': 'IS reversal',
                           '7': 'surface modification'}

    np.set_printoptions(suppress=True)

    sample_folder = 'v3_conus_2000_2020'
    match_flag = 'exact_match'  # exact_match or buffer_match (buffer match means agreement based on three-year window)
    print(f'match_flag: {match_flag}')
    print(f'processing {sample_folder}')

    data_flag = 'annual_nlcd'

    # all data and outputs are stored in the same sample folder
    path_sample = join(rootpath, 'results', 'accuracy_assessment', 'conus_is_change_type')

    # prepare the evaluation data (map extract merged with interpretation record)
    df_evaluation_ard = prepare_nlcd_evaluation_dataframe(sample_folder=sample_folder, path_sample=path_sample)

    # prepare the evaluation data from the original and strata change version
    (array_ori_strata, array_reference_final) = prepare_evaluation_data(df_evaluation_ard, dict_is_change_type,
                                                                        map_column_name='stratum')

    if match_flag == 'exact_match':
        (array_map_final, array_reference_final_v2) = prepare_evaluation_data(df_evaluation_ard, dict_is_change_type,
                                                                              map_column_name='map_type')

    elif match_flag == 'buffer_match':
        # buffer match means if the map type is within three years of the reference type, it is considered a match,
        # otherwise, the exact match is used

        (array_map_exact, array_reference_final_v2) = prepare_evaluation_data(df_evaluation_ard, dict_is_change_type,
                                                                              map_column_name='map_type')

        (array_map_year_0_year_1, array_reference_final_v2) = prepare_evaluation_data(df_evaluation_ard, dict_is_change_type,
                                                                                      map_column_name='map_type_year_0_to_year_1')

        (array_map_year_1_year_2, array_reference_final_v2) = prepare_evaluation_data(df_evaluation_ard, dict_is_change_type,
                                                                                      map_column_name='map_type_year_2_to_year_3')

        array_map_exact = np.asarray(array_map_exact, dtype=int)
        array_map_year_0_year_1 = np.asarray(array_map_year_0_year_1, dtype=int)
        array_map_year_1_year_2 = np.asarray(array_map_year_1_year_2, dtype=int)
        array_reference_final_v2 = np.asarray(array_reference_final_v2, dtype=int)

        array_map_final = np.zeros_like(array_map_exact, dtype=int)

        for p in range(0, len(array_map_final)):

            if ((array_map_exact[p] == array_reference_final_v2[p]) or
                (array_map_year_0_year_1[p] == array_reference_final_v2[p]) or
                (array_map_year_1_year_2[p] == array_reference_final_v2[p])):

                array_map_final[p] = array_reference_final_v2[p]
            else:
                array_map_final[p] = array_map_exact[p]

        # define the categories to avoid missing categories in the confusion matrix
        array_map_final = pd.Categorical(array_map_final, categories=np.arange(1, len(dict_is_change_type) + 1))

    # get the original weight from the CONUS IS change type pixel counts
    (array_weight, array_count) = get_weight_for_whole_conus_is_change_type(array_target_year=np.arange(2000, 2021),
                                                                            data_flag='conus_isp',
                                                                            isp_folder='individual_year_tile_post_processing_binary_is_ndvi015_sm',
                                                                            rootpath_project_folder=rootpath)

    print(f'CONUS pixel count of each stratum: {array_count}')
    print(f'CONUS weight of each stratum: {np.round(array_weight, 4)}')
    print()
    ## report the accuracy of the original strata
    (df_sample,
     df_confusion_seven_strata,
     df_err_adjust_strata_change) = report_strata_change_accuracy(array_ori_strata=array_ori_strata,
                                                                  array_new_map=array_map_final,
                                                                  array_new_reference=array_reference_final,
                                                                  list_count_original_stata=array_count,
                                                                  dict_is_change_type_merge=dict_is_change_type,
                                                                  dict_is_change_type=dict_is_change_type)
    print()

    plot_df_confusion(df_confusion_seven_strata.values,
                      stratum_des=dict_is_change_type,
                      title='IS change types', figsize=(12, 9))

    #  merge the strata change
    dict_is_change_type_merge = {'1': 'no IS change',
                                 '2': 'IS change', }

    array_map_merge = merge_stratum_in_sample(array_sample=array_map_final,
                                              dict_is_change_type_merge=dict_is_change_type_merge)
    array_reference_merge = merge_stratum_in_sample(array_sample=array_reference_final,
                                                    dict_is_change_type_merge=dict_is_change_type_merge)

    # adjust the weight and count
    array_weight_merge = np.zeros([2], dtype=float)
    array_weight_merge[0] = np.sum(array_weight[[0, 1, 6]])
    array_weight_merge[1] = np.sum(array_weight[[2, 3, 4, 5]])

    array_count_merge = np.zeros([2], dtype=float)
    array_count_merge[0] = np.sum(array_count[[0, 1, 6]])
    array_count_merge[1] = np.sum(array_count[[2, 3, 4, 5]])

    ## report the accuracy after strata merge
    (df_sample_merge,
     df_confusion_merge,
     df_err_adjust_strata_change_merge) = report_strata_change_accuracy(array_ori_strata=array_ori_strata,
                                                                        array_new_map=array_map_merge,
                                                                        array_new_reference=array_reference_merge,
                                                                        list_count_original_stata=array_count,
                                                                        dict_is_change_type_merge=dict_is_change_type_merge,
                                                                        dict_is_change_type=dict_is_change_type)
    print()

    plot_df_confusion(df_confusion_merge.values,
                      stratum_des=dict_is_change_type_merge,
                      title='IS change types', figsize=(12, 9))

    ##
    df_err_adjust_strata_change_merge['weight'] = np.nan
    df_err_adjust_strata_change_merge.iloc[0: len(array_weight_merge), -1] = array_weight_merge

    # The variance of the adjusted area (Eq. 10 of Olofsson et al., 2014) must be evaluated over the original
    # sampling strata (the 7 map strata), not over the merged classes, because the merged classes are not
    # SRS strata: the original strata merged into the new classes have very different sampling intensities.
    # sample count matrix: original sampling stratum (7) x adjusted reference class (2)
    array_strata_sample = np.asarray(df_sample_merge['strata']).astype(int)
    array_reference_sample = np.asarray(df_sample_merge['ref_class']).astype(int)
    array_count_ref_strata = np.zeros((len(array_count), len(dict_is_change_type_merge)), dtype=float)
    for s in range(0, len(array_count)):
        for k in range(0, len(dict_is_change_type_merge)):
            array_count_ref_strata[s, k] = np.count_nonzero((array_strata_sample == s + 1) & (array_reference_sample == k + 1))

    (array_mapped_area,
     array_adjusted_area,
     stand_error_area) = get_adjusted_area_and_margin_of_error(data=df_confusion_merge.values,
                                                               df_err_adjust=df_err_adjust_strata_change_merge,
                                                               array_count=array_count_merge,
                                                               confidence_interval=1.96,
                                                               array_count_strata=array_count_ref_strata,
                                                               array_count_ori_strata=array_count)
    print()

    ##
    # # output the dataframe
    # if match_flag == 'exact_match':
    #
    #     output_filename_seven_strata = join(path_sample, f'{sample_folder}_{data_flag}_accuracy_report_output.xlsx')
    #
    #     with pd.ExcelWriter(output_filename_seven_strata) as writer:
    #         df_confusion_seven_strata.to_excel(writer, sheet_name='sample_count_matrix')
    #         df_err_adjust_strata_change.to_excel(writer, sheet_name='error_adjusted_matrix')
    #
    #     output_filename = join(path_sample, f'{sample_folder}_{data_flag}_accuracy_report_strata_merge_output.xlsx')
    #
    #     with pd.ExcelWriter(output_filename) as writer:
    #         df_confusion_merge.to_excel(writer, sheet_name='sample_count_matrix')
    #         df_err_adjust_strata_change_merge.to_excel(writer, sheet_name='error_adjusted_matrix')
    #
    # elif match_flag == 'buffer_match':
    #
    #     output_filename_seven_strata = join(path_sample, f'{sample_folder}_{data_flag}_accuracy_report_buffer_match_output.xlsx')
    #
    #     with pd.ExcelWriter(output_filename_seven_strata) as writer:
    #         df_confusion_seven_strata.to_excel(writer, sheet_name='sample_count_matrix')
    #         df_err_adjust_strata_change.to_excel(writer, sheet_name='error_adjusted_matrix')
    #
    #     output_filename = join(path_sample, f'{sample_folder}_{data_flag}_accuracy_report_strata_merge_buffer_match_output.xlsx')
    #
    #     with pd.ExcelWriter(output_filename) as writer:
    #         df_confusion_merge.to_excel(writer, sheet_name='sample_count_matrix')
    #         df_err_adjust_strata_change_merge.to_excel(writer, sheet_name='error_adjusted_matrix')
