"""
    Calculate the reduction and recovery of IS expansion and intensification at the state level

    For each state, calculate the average IS expansion and intensification area during three periods:
        2005-2008: before the 2008 financial crisis
        2008-2011: during/after the 2008 financial crisis
        2017-2020: recovery period

    Then calculate the reduction and recovery percentage of IS expansion and intensification:

        reduction percentage = (average_2008_2011 - average_2005_2008) / average_2005_2008 * 100
        recovery percentage  = average_2017_2020 / average_2005_2008 * 100

    Data: results/isp_change_stats/state_level/state_is_area_change_adjust_cluster_1988_2020.csv
"""

import numpy as np
import os
from os.path import join
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

rootpath = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def generate_dataframe_to_record_is_reduction_recovery_states(df_state_reduction_recovery_stats,
                                                              i_state,
                                                              df_is_change_sum_plot):
    """
    Record the average IS expansion and intensification area for the three periods,
    and the reduction/recovery percentages, for a single state.

    :param df_state_reduction_recovery_stats: the dataframe to record the results (one row per state)
    :param i_state: the index of the state in the dataframe
    :param df_is_change_sum_plot: the IS change summary dataframe for the state
    :return:
    """

    # define the three periods based on the starting year (year_1) of the year-to-year change
    mask_2005_2008 = (df_is_change_sum_plot['year_1'] >= 2005) & (df_is_change_sum_plot['year_1'] < 2008)
    mask_2008_2011 = (df_is_change_sum_plot['year_1'] >= 2008) & (df_is_change_sum_plot['year_1'] < 2011)
    mask_2017_2020 = (df_is_change_sum_plot['year_1'] >= 2017) & (df_is_change_sum_plot['year_1'] < 2020)

    # average IS expansion area (m^2/year), adjusted
    avg_is_expansion_2005_2008 = df_is_change_sum_plot.loc[mask_2005_2008, 'area_is_expansion_adjust'].mean()
    avg_is_expansion_2008_2011 = df_is_change_sum_plot.loc[mask_2008_2011, 'area_is_expansion_adjust'].mean()
    avg_is_expansion_2017_2020 = df_is_change_sum_plot.loc[mask_2017_2020, 'area_is_expansion_adjust'].mean()

    # average IS intensification area (m^2/year), adjusted
    avg_is_intensification_2005_2008 = df_is_change_sum_plot.loc[mask_2005_2008, 'area_is_intensification_adjust'].mean()
    avg_is_intensification_2008_2011 = df_is_change_sum_plot.loc[mask_2008_2011, 'area_is_intensification_adjust'].mean()
    avg_is_intensification_2017_2020 = df_is_change_sum_plot.loc[mask_2017_2020, 'area_is_intensification_adjust'].mean()

    ## record the average areas (convert to km^2/year)
    df_state_reduction_recovery_stats.loc[i_state, 'avg_is_expansion_2005_2008'] = avg_is_expansion_2005_2008 / 1000000
    df_state_reduction_recovery_stats.loc[i_state, 'avg_is_expansion_2008_2011'] = avg_is_expansion_2008_2011 / 1000000
    df_state_reduction_recovery_stats.loc[i_state, 'avg_is_expansion_2017_2020'] = avg_is_expansion_2017_2020 / 1000000

    df_state_reduction_recovery_stats.loc[i_state, 'avg_is_intensification_2005_2008'] = avg_is_intensification_2005_2008 / 1000000
    df_state_reduction_recovery_stats.loc[i_state, 'avg_is_intensification_2008_2011'] = avg_is_intensification_2008_2011 / 1000000
    df_state_reduction_recovery_stats.loc[i_state, 'avg_is_intensification_2017_2020'] = avg_is_intensification_2017_2020 / 1000000

    ## reduction percentage (relative change from 2005-2008 to 2008-2011, negative value means reduction)
    reduction_pct_is_expansion = (avg_is_expansion_2008_2011 - avg_is_expansion_2005_2008) / avg_is_expansion_2005_2008 * 100
    reduction_pct_is_intensification = (avg_is_intensification_2008_2011 - avg_is_intensification_2005_2008) / avg_is_intensification_2005_2008 * 100

    df_state_reduction_recovery_stats.loc[i_state, 'reduction_pct_is_expansion'] = reduction_pct_is_expansion
    df_state_reduction_recovery_stats.loc[i_state, 'reduction_pct_is_intensification'] = reduction_pct_is_intensification

    ## recovery percentage (relative to the 2005-2008 baseline)
    recovery_pct_is_expansion = avg_is_expansion_2017_2020 / avg_is_expansion_2005_2008 * 100
    recovery_pct_is_intensification = avg_is_intensification_2017_2020 / avg_is_intensification_2005_2008 * 100

    df_state_reduction_recovery_stats.loc[i_state, 'recovery_pct_is_expansion'] = recovery_pct_is_expansion
    df_state_reduction_recovery_stats.loc[i_state, 'recovery_pct_is_intensification'] = recovery_pct_is_intensification

    return df_state_reduction_recovery_stats


def plot_boxplot_is_component_reduction_recovery(df_state_reduction_recovery_stats,
                                                 fig_size=(14, 10),
                                                 box_line_width=4.0,
                                                 axes_line_width=2.0,
                                                 tick_label_size=24,
                                                 axis_label_size=26,
                                                 mean_point_marker_size=14,
                                                 showfliers=True,
                                                 y_lim_reduction=None,
                                                 y_lim_recovery=None):
    """
    Boxplot comparing the IS expansion vs intensification reduction and recovery
    percentage across all states.

    Two side-by-side panels:
        left  : reduction percentage (IS expansion vs IS intensification)
        right : recovery percentage  (IS expansion vs IS intensification)

    :param df_state_reduction_recovery_stats: dataframe with one row per state,
        containing the columns reduction_pct_is_expansion,
        reduction_pct_is_intensification, recovery_pct_is_expansion and
        recovery_pct_is_intensification.
    :param fig_size: figure size (width, height) in inches.
    :param box_line_width: line width of the box, whisker, cap and median.
    :param axes_line_width: line width of the axes spines.
    :param tick_label_size: font size of the tick labels.
    :param axis_label_size: font size of the axis labels.
    :param mean_point_marker_size: marker size of the mean point.
    :param showfliers: whether to show the outlier points.
    :param y_lim_reduction: y-axis limits for the reduction panel (or None for auto).
    :param y_lim_recovery: y-axis limits for the recovery panel (or None for auto).
    :return: the matplotlib figure.
    """
    sns.set_style(style="white")
    plt.rcParams['font.family'] = 'Arial'

    df = df_state_reduction_recovery_stats

    component_labels = ['IS expansion', 'IS intensification']

    # colors for the two components (IS expansion, IS intensification)
    list_component_color = ['#e50000', '#9f28eb']

    # long-form dataframes for seaborn
    df_reduction = pd.DataFrame({
        'component': np.repeat(component_labels, len(df)),
        'percentage': np.concatenate([df['reduction_pct_is_expansion'].values,
                                      df['reduction_pct_is_intensification'].values]),
    })

    df_recovery = pd.DataFrame({
        'component': np.repeat(component_labels, len(df)),
        'percentage': np.concatenate([df['recovery_pct_is_expansion'].values,
                                      df['recovery_pct_is_intensification'].values]),
    })

    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=fig_size)

    for ax, data, y_label, y_lim in zip(
            axes,
            [df_reduction, df_recovery],
            ['Reduction percentage (%)', 'Recovery percentage (%)'],
            [y_lim_reduction, y_lim_recovery]):

        # extract the two groups (drop NaN)
        array_expansion = data.loc[data['component'] == 'IS expansion', 'percentage'].dropna().values
        array_intensification = data.loc[data['component'] == 'IS intensification', 'percentage'].dropna().values

        bp = ax.boxplot([array_expansion, array_intensification],
                        labels=component_labels,
                        patch_artist=True,
                        showmeans=True,
                        showfliers=showfliers,
                        widths=0.5,
                        boxprops=dict(linewidth=box_line_width, facecolor='none'),
                        whiskerprops=dict(linestyle='-', linewidth=box_line_width),
                        medianprops=dict(linewidth=box_line_width),
                        capprops=dict(linewidth=box_line_width),
                        meanprops=dict(marker='o', linestyle='none',
                                       markersize=mean_point_marker_size),
                        flierprops=dict(marker='^', linestyle='none', markersize=14))

        # color the box border, whiskers, caps, medians and outliers per component,
        # while keeping the box interior empty
        for i, color in enumerate(list_component_color):
            # box: keep the fill empty, use the component color for the border
            bp['boxes'][i].set_facecolor('none')
            bp['boxes'][i].set_edgecolor(color)

            # whiskers (2 per box) and caps (2 per box)
            for whisker in bp['whiskers'][i * 2:i * 2 + 2]:
                whisker.set_color(color)
            for cap in bp['caps'][i * 2:i * 2 + 2]:
                cap.set_color(color)

            # median line
            bp['medians'][i].set_color(color)

            # outlier points
            bp['fliers'][i].set_markeredgecolor(color)
            bp['fliers'][i].set_markerfacecolor(color)

            # mean point uses the component color
            bp['means'][i].set_markeredgecolor(color)
            bp['means'][i].set_markerfacecolor(color)

        for spine in ax.spines.values():
            spine.set_linewidth(axes_line_width)

        ax.tick_params(axis='x', labelsize=tick_label_size, direction='out', length=4,
                       width=axes_line_width, top=False, which='major')
        ax.tick_params(axis='y', labelsize=tick_label_size, direction='out', length=4,
                       width=axes_line_width, left=True, which='major')

        # ax.set_xlabel('IS change component', size=axis_label_size)
        ax.set_ylabel(y_label, size=axis_label_size)

        if y_lim is not None:
            ax.set_ylim(y_lim)

    plt.tight_layout()
    plt.show()

    return fig


def print_paired_comparison_stats(df_state_reduction_recovery_stats):
    """
    Print the paired comparison (Wilcoxon signed-rank test) between IS expansion
    and IS intensification for the reduction and recovery percentages.
    """
    df = df_state_reduction_recovery_stats

    # drop states with missing values for a fair paired comparison
    mask_valid = df[['reduction_pct_is_expansion', 'reduction_pct_is_intensification',
                     'recovery_pct_is_expansion', 'recovery_pct_is_intensification']].notna().all(axis=1)
    df_valid = df[mask_valid]

    print('\n================ Paired comparison (expansion vs intensification) ================')

    for attribute_pair, label in [
        (('reduction_pct_is_expansion', 'reduction_pct_is_intensification'), 'Reduction percentage'),
        (('recovery_pct_is_expansion', 'recovery_pct_is_intensification'), 'Recovery percentage'),
    ]:
        x = df_valid[attribute_pair[0]].values
        y = df_valid[attribute_pair[1]].values

        print(f'\n--- {label} (n = {len(x)}) ---')
        print(f'  IS expansion     : mean = {np.nanmean(x):.3f} %, median = {np.nanmedian(x):.3f} %')
        print(f'  IS intensification: mean = {np.nanmean(y):.3f} %, median = {np.nanmedian(y):.3f} %')

        if len(x) >= 2:
            stat, p_value = stats.wilcoxon(x, y)
            print(f'  Wilcoxon signed-rank test: statistic = {stat:.3f}, p-value = {p_value:.4f}')


# def main():
if __name__ == '__main__':

    # state-level adjusted IS change area (mapped and adjusted areas, 1988-2020)
    state_stats_folder = join(rootpath, 'results', 'isp_change_stats', 'state_level')
    df_is_change_sum_state_all = pd.read_csv(
        join(state_stats_folder, 'state_is_area_change_adjust_cluster_1988_2020.csv'))

    # one row per state to record the reduction/recovery statistics
    df_state_reduction_recovery_stats = (
        df_is_change_sum_state_all[['id', 'STUSPS', 'NAME']]
        .drop_duplicates()
        .sort_values('id')
        .reset_index(drop=True))

    ##
    for i_state in range(0, len(df_state_reduction_recovery_stats)):
    # for i_state in range(0, 1):
        state_id = df_state_reduction_recovery_stats['id'].values[i_state]
        state_short_name = df_state_reduction_recovery_stats['STUSPS'].values[i_state]
        state_name = df_state_reduction_recovery_stats['NAME'].values[i_state]

        # adjusted IS change summary dataframe for this state
        df_is_change_sum_state = df_is_change_sum_state_all[
            df_is_change_sum_state_all['id'].values == state_id].reset_index(drop=True)

        df_state_reduction_recovery_stats = generate_dataframe_to_record_is_reduction_recovery_states(
            df_state_reduction_recovery_stats,
            i_state,
            df_is_change_sum_state)

        print(f'state: {state_name}')
        reduction_pct_is_expansion = df_state_reduction_recovery_stats.loc[i_state, 'reduction_pct_is_expansion']
        reduction_pct_is_intensification = df_state_reduction_recovery_stats.loc[i_state, 'reduction_pct_is_intensification']
        recovery_pct_is_expansion = df_state_reduction_recovery_stats.loc[i_state, 'recovery_pct_is_expansion']
        recovery_pct_is_intensification = df_state_reduction_recovery_stats.loc[i_state, 'recovery_pct_is_intensification']

        print(f'  reduction_pct_is_expansion: {reduction_pct_is_expansion:.3f} %, '
              f'recovery_pct_is_expansion: {recovery_pct_is_expansion:.3f} %')
        print(f'  reduction_pct_is_intensification: {reduction_pct_is_intensification:.3f} %, '
              f'recovery_pct_is_intensification: {recovery_pct_is_intensification:.3f} %')

    ## =========================================================================
    ## Compare expansion vs intensification (reduction & recovery) and build a four-quadrant classification.
    ##
    ## Comparison rule (per user's choice):
    ##   reduction_pct is negative when the area declines, so "reduction higher" means "reduced more" (more negative):
    ##   expansion reduction_pct  <  intensification reduction_pct  =>  "expansion reduction higher"
    ##   expansion recovery_pct   >  intensification recovery_pct   =>  "expansion recovery higher"
    ## =========================================================================
    df = df_state_reduction_recovery_stats

    df['expansion_reduction_higher'] = df['reduction_pct_is_expansion'] < df['reduction_pct_is_intensification']
    df['expansion_recovery_higher'] = df['recovery_pct_is_expansion'] > df['recovery_pct_is_intensification']

    key_cols = ['reduction_pct_is_expansion', 'reduction_pct_is_intensification',
                'recovery_pct_is_expansion', 'recovery_pct_is_intensification']
    nan_mask = df[key_cols].isna().any(axis=1)

    def assign_quadrant(row):
        if any(pd.isna(row[c]) for c in key_cols):
            return 'N/A (missing)'
        if row['expansion_reduction_higher'] and row['expansion_recovery_higher']:
            return 'Q1'
        elif row['expansion_reduction_higher'] and not row['expansion_recovery_higher']:
            return 'Q2'
        elif not row['expansion_reduction_higher'] and row['expansion_recovery_higher']:
            return 'Q3'
        else:
            return 'Q4'

    df['quadrant'] = df.apply(assign_quadrant, axis=1)

    print('\n================ Four-quadrant summary ================')
    print('Comparison rule:')
    print('  reduction: expansion reduced more  (reduction_pct more negative)')
    print('  recovery : expansion recovery_pct  > intensification recovery_pct')

    n_total = len(df)
    n_valid = int((~nan_mask).sum())
    n_reduction_higher = int(df.loc[~nan_mask, 'expansion_reduction_higher'].sum())
    n_recovery_higher = int(df.loc[~nan_mask, 'expansion_recovery_higher'].sum())

    print(f'\n# states (valid) where expansion reduced more than intensification '
          f'(expansion reduction_pct < intensification reduction_pct): {n_reduction_higher} / {n_valid}')
    print(f'# states (valid) where expansion recovery_pct  > intensification recovery_pct : '
          f'{n_recovery_higher} / {n_valid}')

    if nan_mask.any():
        print(f'\n[WARNING] {int(nan_mask.sum())} state(s) with missing metrics (excluded):')
        print('  ' + ', '.join(df.loc[nan_mask, 'NAME'].tolist()))

    quadrant_desc = {
        'Q1': 'expansion reduction higher  & expansion recovery higher',
        'Q2': 'expansion reduction higher  & expansion recovery lower/equal',
        'Q3': 'expansion reduction lower/equal & expansion recovery higher',
        'Q4': 'expansion reduction lower/equal & expansion recovery lower/equal',
    }

    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        sub = df[df['quadrant'] == q]
        names = sub['NAME'].tolist()
        print(f'\n[{q}] {quadrant_desc[q]}   (n = {len(sub)})')
        print('  ' + ', '.join(names))

    ## =========================================================================
    ## Boxplot: compare IS expansion vs intensification reduction & recovery
    ## =========================================================================
    print_paired_comparison_stats(df_state_reduction_recovery_stats)

    plot_boxplot_is_component_reduction_recovery(df_state_reduction_recovery_stats=df_state_reduction_recovery_stats,
                                                 fig_size=(15, 8.5),
                                                 box_line_width=4.5,
                                                 axes_line_width=2.5,
                                                 tick_label_size=30,
                                                 axis_label_size=33,
                                                 mean_point_marker_size=16,
                                                 showfliers=True,
                                                 y_lim_reduction=None,
                                                 y_lim_recovery=None)
