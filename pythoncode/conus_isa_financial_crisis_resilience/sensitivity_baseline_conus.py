"""
Test the sensitivity of CONUS-level IS reduction and recovery percentages to
window length (1-6 years) and the position of the pre-crisis moving window.

For a window of length L, the post-crisis and recovery periods are fixed as
[2008, 2008+L] and [2020-L, 2020], while the pre-crisis window moves from
[1988+L, 1988+2L] to [2008-L, 2008].
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd

# global font settings: Arial with enlarged sizes
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 18,
    'axes.titlesize': 20,
    'axes.labelsize': 20,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 16,
    'axes.unicode_minus': False,
})

WINDOW_LENGTHS = np.arange(1, 7)
CONUS_LEVEL_SUMMARY = Path('results') / 'isp_change_stats' / 'conus_level' \
                      / 'conus_is_area_change_adjust_cluster_1988_2020.csv'


def load_conus_annual_is(rootpath):
    """
        build the conus annual IS table (one single region) from the conus_level
        adjusted CSV under code_for_publication/results

        the summary table is pairwise (year_1, year_2), so take the value of year_1
        for each row and append the year_2 of the last row to get the full annual
        series (1988-2020)

        adjusted IS area is used here, the same as state / msa level

        :return: DataFrame with one row and columns ['region_id', 'region_name', is_area_YYYY, is_pct_YYYY]
    """

    csv_path = Path(rootpath) / CONUS_LEVEL_SUMMARY
    df_is_change_sum_conus = pd.read_csv(csv_path)

    years = np.arange(1988, 1988 + len(df_is_change_sum_conus) + 1)

    is_area = np.concatenate([df_is_change_sum_conus['is_area_year_1_adjust'].values,
                              df_is_change_sum_conus['is_area_year_2_adjust'].values[-1:]])

    total_area = df_is_change_sum_conus['total_area'].iloc[0]

    annual_is_dict = {'region_id': 'CONUS', 'region_name': 'Conus', 'total_area': total_area}

    for year, area in zip(years, is_area):
        annual_is_dict[f'is_area_{year}'] = area
        annual_is_dict[f'is_pct_{year}'] = area / total_area * 100

    df_annual_is = pd.DataFrame([annual_is_dict])

    return df_annual_is


def calculate_growth_rate(df_annual_is, start_year, end_year):
    """Return the annual change in CONUS IS area (km^2) over a time window."""
    return ((df_annual_is[f'is_area_{end_year}'].iloc[0]
             - df_annual_is[f'is_area_{start_year}'].iloc[0])
            / (end_year - start_year) / 1000.0 / 1000.0)


def calculate_reduction_rate_sensitivity(df_annual_is,
                                         level,
                                         window_start_years,
                                         window_length,
                                         post_crisis_start_year,
                                         post_crisis_end_year):
    """
        calculate the reduction rate of IS increase for each sliding three-year baseline window

        :param df_annual_is: annual IS table, must contain the is_pct_YYYY columns,
                             together with 'region_id' and 'region_name'
        :param level: 'conus', 'state' or 'msa'
        :return: DataFrame with columns ['level', 'region_id', 'region_name',
                                         'start_year', 'end_year', 'reduction_rate']
    """

    window_start_years = np.asarray(window_start_years)
    window_end_years = window_start_years + window_length

    # collect every is_pct_YYYY column once, sorted by ascending year
    is_pct_cols = df_annual_is.filter(regex=r'^is_pct_\d+$', axis='columns').columns
    is_pct_years = is_pct_cols.str.extract(r'(\d+)$', expand=False).astype(int).to_numpy()
    order = np.argsort(is_pct_years)
    is_pct_years = is_pct_years[order]
    is_pct_cols = is_pct_cols[order]

    # (n_regions, n_years) matrix of IS percentages, columns ordered by year
    is_pct = df_annual_is[is_pct_cols].to_numpy(dtype=float)

    def column_index(year):
        idx = np.searchsorted(is_pct_years, year)
        if idx >= is_pct_years.size or is_pct_years[idx] != year:
            raise KeyError(f'column is_pct_{year} not found in df_annual_is')
        return idx

    # IS increase rate (%/year) of the fixed post-crisis window, shape (n_regions,)
    is_pct_post_start = is_pct[:, column_index(post_crisis_start_year)]
    is_pct_post_end = is_pct[:, column_index(post_crisis_end_year)]
    is_increase_rate_post = (is_pct_post_end - is_pct_post_start) \
                            / (post_crisis_end_year - post_crisis_start_year)

    # IS percentages at each baseline window start / end, shape (n_regions, n_windows)
    start_idx = np.searchsorted(is_pct_years, window_start_years)
    end_idx = np.searchsorted(is_pct_years, window_end_years)
    if not (np.all(is_pct_years[start_idx] == window_start_years)
            and np.all(is_pct_years[end_idx] == window_end_years)):
        raise KeyError('one or more is_pct_YYYY columns required by the windows are missing')

    is_pct_window_start = is_pct[:, start_idx]
    is_pct_window_end = is_pct[:, end_idx]

    # IS increase rate (%/year) of each baseline window, shape (n_regions, n_windows)
    is_increase_rate_window = (is_pct_window_end - is_pct_window_start) / window_length

    # abnormal values (e.g. negative increase rate) are kept as they are,
    # only the exact zero denominator (undefined) is set to NaN
    with np.errstate(divide='ignore', invalid='ignore'):
        is_reduction_rate = (is_increase_rate_post[:, None] - is_increase_rate_window) \
                            / is_increase_rate_window * 100

    is_reduction_rate = np.where(np.isinf(is_reduction_rate), np.nan, is_reduction_rate)

    n_regions, n_windows = is_reduction_rate.shape

    # window-major long table, matching the previous loop-based row order
    df_reduction_sensitivity_level = pd.DataFrame({
        'level': level,
        'region_id': np.tile(df_annual_is['region_id'].to_numpy(), n_windows),
        'region_name': np.tile(df_annual_is['region_name'].to_numpy(), n_windows),
        'start_year': np.repeat(window_start_years, n_regions),
        'end_year': np.repeat(window_end_years, n_regions),
        'reduction_rate': is_reduction_rate.T.ravel(),
    })

    return df_reduction_sensitivity_level


def calculate_length_sensitivity(df_annual_is, window_lengths=WINDOW_LENGTHS):
    """Calculate CONUS reduction and recovery percentages for each window length
    and each moving pre-crisis window."""
    frames = []

    for length in window_lengths:
        pre_start_years = np.arange(1988, 2008 - length + 1)
        post_end = 2008 + length
        recovery_start = 2020 - length

        post_crisis_growth_rate = calculate_growth_rate(df_annual_is, 2008, post_end)
        recovery_growth_rate = calculate_growth_rate(df_annual_is, recovery_start, 2020)

        df_length = calculate_reduction_rate_sensitivity(
            df_annual_is,
            level='conus',
            window_start_years=pre_start_years,
            window_length=length,
            post_crisis_start_year=2008,
            post_crisis_end_year=post_end,
        )

        df_length = df_length[['start_year', 'end_year', 'reduction_rate']].rename(
            columns={'start_year': 'pre_crisis_start_year',
                     'end_year': 'pre_crisis_end_year'})

        df_length.insert(0, 'window_length', length)
        df_length['post_crisis_start_year'] = 2008
        df_length['post_crisis_end_year'] = post_end
        df_length['recovery_start_year'] = recovery_start
        df_length['recovery_end_year'] = 2020

        df_length['pre_crisis_growth_rate'] = [
            calculate_growth_rate(df_annual_is, start_year, end_year)
            for start_year, end_year
            in zip(df_length['pre_crisis_start_year'], df_length['pre_crisis_end_year'])]
        df_length['post_crisis_growth_rate'] = post_crisis_growth_rate
        df_length['recovery_growth_rate'] = recovery_growth_rate
        df_length['recovery_rate'] = (recovery_growth_rate
                                      / df_length['pre_crisis_growth_rate'] * 100)

        frames.append(df_length)

    return pd.concat(frames, ignore_index=True)


def plot_length_sensitivity(df_sensitivity):
    """Plot reduction and recovery percentages against the pre-crisis window
    end year, one panel per window length."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)

    for ax, length in zip(axes.flat, WINDOW_LENGTHS):
        df_plot = df_sensitivity[df_sensitivity['window_length'] == length]

        ax.plot(df_plot['pre_crisis_end_year'], df_plot['reduction_rate'],
                marker='o', linewidth=2)
        ax.plot(df_plot['pre_crisis_end_year'], df_plot['recovery_rate'],
                marker='s', linewidth=2)
        ax.axhline(0, color='gray', linewidth=1, linestyle='--')
        ax.set_title(f'{length}-year window')
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{int(x) % 100:02d}'))
        ax.yaxis.set_major_locator(MultipleLocator(20))
        ax.set_ylim(-80, 84)
        ax.grid(axis='y', alpha=0.25)

    for ax in axes[-1]:
        ax.set_xlabel('End year of pre-crisis window')
    for ax in axes[:, 0]:
        ax.set_ylabel('Percentage (%)')
    fig.tight_layout()
    plt.show()


# def main():
if __name__ == '__main__':
    rootpath = Path(__file__).resolve().parents[2]
    df_annual_is = load_conus_annual_is(rootpath)

    # calculate the average IS change area per year from 1988 to 2000
    avg_is_change_per_year_1988_2000 = calculate_growth_rate(df_annual_is, 1988, 2000)
    print(f'Average IS change per year (1988-2000): {avg_is_change_per_year_1988_2000:.4f} km^2/year')

    avg_is_change_per_year_2008_2011 = calculate_growth_rate(df_annual_is, 2008, 2011)
    print(f'Average IS change per year (2008-2011): {avg_is_change_per_year_2008_2011:.4f} km^2/year')

    print((avg_is_change_per_year_2008_2011 - avg_is_change_per_year_1988_2000) / avg_is_change_per_year_1988_2000)

    avg_is_change_per_year_2017_2020 = calculate_growth_rate(df_annual_is, 2017, 2020)
    print(f'Average IS change per year (2017-2020): {avg_is_change_per_year_2017_2020:.4f} km^2/year')

    print((avg_is_change_per_year_2017_2020 - avg_is_change_per_year_1988_2000) / avg_is_change_per_year_1988_2000)

    df_sensitivity = calculate_length_sensitivity(df_annual_is)

    output_folder = (rootpath / 'results' / 'isp_change_stats' /
                     'reduction_window_sensitivity')
    output_folder.mkdir(parents=True, exist_ok=True)
    output_table = output_folder / 'reduction_recovery_length_conus.xlsx'

    df_sensitivity.to_excel(output_table, index=False)
    plot_length_sensitivity(df_sensitivity)

    # print(df_sensitivity.to_string(index=False))
    # print(f'Saved table to: {output_table}')
    # print(f'Saved figure to: {output_figure}')




