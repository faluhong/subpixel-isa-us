"""
    IS increase contribution from expansion and intensification at the state level

    calculate the contribution of expansion and intensification to the IS increase part

    Data: results/isp_change_stats/state_level/state_is_area_change_adjust_cluster_1988_2020.csv
"""

import numpy as np
import os
from os.path import join
import pandas as pd

rootpath = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def generate_dataframe_to_record_is_increase_contribution_states(df_state_is_contribution_stats,
                                                                 i_state,
                                                                 df_is_change_sum_plot):
    """
    generate a dataframe to record the IS increase contribution from expansion and intensification at the state level
    (based on the adjusted IS change area)

    :param df_state_is_contribution_stats: the dataframe to record the results (one row per state)
    :param i_state: the index of the state in the dataframe
    :param df_is_change_sum_plot: the adjusted IS change summary dataframe for the state
    :return:
    """

    area_is_expansion = df_is_change_sum_plot['area_is_expansion_adjust'].sum()
    area_is_intensification = df_is_change_sum_plot['area_is_intensification_adjust'].sum()
    total_is_increase_area = area_is_expansion + area_is_intensification

    prop_is_expansion = area_is_expansion / total_is_increase_area
    prop_is_intensification = area_is_intensification / total_is_increase_area

    df_state_is_contribution_stats.loc[i_state, 'area_is_expansion_adjust'] = area_is_expansion
    df_state_is_contribution_stats.loc[i_state, 'area_is_intensification_adjust'] = area_is_intensification

    df_state_is_contribution_stats.loc[i_state, 'total_is_increase_area_adjust'] = total_is_increase_area

    df_state_is_contribution_stats.loc[i_state, 'prop_is_expansion_adjust'] = prop_is_expansion
    df_state_is_contribution_stats.loc[i_state, 'prop_is_intensification_adjust'] = prop_is_intensification

    return df_state_is_contribution_stats


def generate_dataframe_to_record_is_intensification_share_change_states(df_state_is_share_change_stats,
                                                                        i_state,
                                                                        df_is_change_sum_plot_adjust):
    """
    Record the IS intensification share for the two periods [1988, 2008] and [2009, 2020],
    and the change between them, for a single state, based on the adjusted IS change area.

    The IS intensification share for a period is the proportion of the adjusted IS
    intensification area in the total adjusted IS increase (IS expansion + IS intensification)
    over that period:

        share = sum(area_is_intensification_adjust)
                / (sum(area_is_expansion_adjust) + sum(area_is_intensification_adjust))

    Period definition (year_1 is the start year of each year-to-year IS change):
        [1988, 2008]: year_1 in [1988, 2007]  -> IS increase from 1988 to 2008 (pre-crisis)
        [2009, 2020]: year_1 in [2008, 2019]  -> IS increase from 2009 to 2020 (post-crisis)

    The year-to-year change 2008 -> 2009 (year_1 = 2008) is the financial-crisis
    transition and is assigned to the post-crisis period [2009, 2020], so the two
    periods together cover the full 1988-2020 record without overlap or gap.

    :param df_state_is_share_change_stats: the dataframe to record the results (one row per state)
    :param i_state: the index of the state in the dataframe
    :param df_is_change_sum_plot_adjust: the adjusted IS change summary dataframe for the state
    :return:
    """

    # period 1: [1988, 2008] (pre-crisis)
    mask_period_1988_2008 = (df_is_change_sum_plot_adjust['year_1'] >= 1988) & (df_is_change_sum_plot_adjust['year_1'] <= 2007)

    # period 2: [2009, 2020] (post-crisis)
    mask_period_2009_2020 = (df_is_change_sum_plot_adjust['year_1'] >= 2008) & (df_is_change_sum_plot_adjust['year_1'] <= 2019)

    for period_label, mask_period in [('1988_2008', mask_period_1988_2008),
                                      ('2009_2020', mask_period_2009_2020)]:

        area_is_expansion_period = df_is_change_sum_plot_adjust.loc[mask_period, 'area_is_expansion_adjust'].sum()
        area_is_intensification_period = df_is_change_sum_plot_adjust.loc[mask_period, 'area_is_intensification_adjust'].sum()

        total_is_increase_period = area_is_expansion_period + area_is_intensification_period

        prop_is_intensification_period = area_is_intensification_period / total_is_increase_period

        df_state_is_share_change_stats.loc[i_state, f'area_is_expansion_adjust_{period_label}'] = area_is_expansion_period
        df_state_is_share_change_stats.loc[i_state, f'area_is_intensification_adjust_{period_label}'] = area_is_intensification_period
        df_state_is_share_change_stats.loc[i_state, f'total_is_increase_area_adjust_{period_label}'] = total_is_increase_period
        df_state_is_share_change_stats.loc[i_state, f'prop_is_intensification_adjust_{period_label}'] = prop_is_intensification_period

    # change in the IS intensification share from [1988, 2008] to [2009, 2020]
    prop_is_intensification_change = (df_state_is_share_change_stats.loc[i_state, 'prop_is_intensification_adjust_2009_2020']
                                      - df_state_is_share_change_stats.loc[i_state, 'prop_is_intensification_adjust_1988_2008'])

    df_state_is_share_change_stats.loc[i_state, 'prop_is_intensification_adjust_change'] = prop_is_intensification_change

    return df_state_is_share_change_stats


# def main():
if __name__ == '__main__':

    # state-level adjusted IS change area (mapped and adjusted areas, 1988-2020)
    state_stats_folder = join(rootpath, 'results', 'isp_change_stats', 'state_level')
    df_is_change_sum_state_all = pd.read_csv(
        join(state_stats_folder, 'state_is_area_change_adjust_cluster_1988_2020.csv'))

    array_year_plot = np.arange(1988, 2021, 1)

    # one row per state
    df_state_is_contribution_stats = (df_is_change_sum_state_all[['id', 'STUSPS', 'NAME']]
                                      .drop_duplicates()
                                      .sort_values('id')
                                      .reset_index(drop=True))
    df_state_is_intensification_share_change = df_state_is_contribution_stats.copy()

    ##
    for i_state in range(0, len(df_state_is_contribution_stats)):
    # for i_state in range(0, 1):
        state_id = df_state_is_contribution_stats['id'].values[i_state]
        state_name = df_state_is_contribution_stats['NAME'].values[i_state]

        # adjusted IS change summary dataframe for this state (1988-2020 year-to-year pairs)
        df_is_change_sum_plot_adjust = df_is_change_sum_state_all[
            np.isin(df_is_change_sum_state_all['id'].values, state_id)
            & np.isin(df_is_change_sum_state_all['year_1'].values, array_year_plot[0:-1])].sort_values('year_1').reset_index(drop=True)

        ##
        df_state_is_contribution_stats = generate_dataframe_to_record_is_increase_contribution_states(
            df_state_is_contribution_stats=df_state_is_contribution_stats,
            i_state=i_state,
            df_is_change_sum_plot=df_is_change_sum_plot_adjust)

        df_state_is_intensification_share_change = generate_dataframe_to_record_is_intensification_share_change_states(
            df_state_is_share_change_stats=df_state_is_intensification_share_change,
            i_state=i_state,
            df_is_change_sum_plot_adjust=df_is_change_sum_plot_adjust)

        print('adjusted results')
        prop_is_expansion_adjust = df_state_is_contribution_stats.loc[i_state, 'prop_is_expansion_adjust']
        prop_is_intensification_adjust = df_state_is_contribution_stats.loc[i_state, 'prop_is_intensification_adjust']
        print(f'state: {state_name}, prop_is_expansion_adjust: {prop_is_expansion_adjust:.3f}, prop_is_intensification_adjust: {prop_is_intensification_adjust:.3f}')

        print('IS intensification share change (adjusted)')
        prop_is_intensification_1988_2008 = df_state_is_intensification_share_change.loc[i_state, 'prop_is_intensification_adjust_1988_2008']
        prop_is_intensification_2009_2020 = df_state_is_intensification_share_change.loc[i_state, 'prop_is_intensification_adjust_2009_2020']
        prop_is_intensification_change = df_state_is_intensification_share_change.loc[i_state, 'prop_is_intensification_adjust_change']
        print(f'state: {state_name}, share 1988-2008: {prop_is_intensification_1988_2008:.3f}, '
              f'share 2009-2020: {prop_is_intensification_2009_2020:.3f}, change: {prop_is_intensification_change:+.3f}')

    ##
    print(np.count_nonzero(df_state_is_intensification_share_change['prop_is_intensification_adjust_change'] > 0))
    print(np.count_nonzero(df_state_is_intensification_share_change['prop_is_intensification_adjust_change'] < 0))
