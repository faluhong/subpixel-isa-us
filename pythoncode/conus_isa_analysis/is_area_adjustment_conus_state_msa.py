"""
    Calculate the IS area change statistics at CONUS, state, and MSA (M1 only) levels
    from the aggregated IS change histograms, and adjust the IS area using the
    weighted regression results.

    Outputs (1988-2020, i.e. year pairs 1988-1989 ... 2019-2020, 32 rows per region):
        results/isp_change_stats/conus_level/conus_is_area_change_adjust_1988_2020.csv
        results/isp_change_stats/state_level/state_is_area_change_adjust_1988_2020.csv
        results/isp_change_stats/state_level/state_is_area_change_adjust_1988_2020.gpkg
        results/isp_change_stats/msa_level/msa_m1_is_area_change_adjust_1988_2020.csv
        results/isp_change_stats/msa_level/msa_m1_is_area_change_adjust_1988_2020.gpkg
"""

import os
from os.path import join, exists
import sys

# utils_is_change_adjustment_reg.py derives rootpath from the current working
# directory, so make sure the cwd is this script's directory before importing it.
script_dir = os.path.dirname(os.path.abspath(__file__))
if os.path.abspath(os.getcwd()) != script_dir:
    os.chdir(script_dir)

rootpath = os.path.abspath(join(script_dir, '../..'))
path_pythoncode = join(rootpath, 'pythoncode')
sys.path.append(path_pythoncode)
sys.path.append(rootpath)    # for imports such as `from pythoncode.util_function...`

import numpy as np
import pandas as pd
import geopandas as gpd

from accuracy_assessment.utils_is_change_adjustment_reg import (
    get_weight_regression_results,
    generate_adjusted_conus_is_change_dataframe,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
AGGREGATION_FOLDER = 'K:/CSM_project/product_for_publication/aggregation'   # replace with your own path
STATE_AGG_FOLDER = join(AGGREGATION_FOLDER, 'state_level')
MSA_AGG_FOLDER = join(AGGREGATION_FOLDER, 'msa_level')

STATE_BASIC_INFO_GPKG = join(rootpath, 'data', 'shapefile', 'CONUS_boundary',
                             'tl_2023_us_state', 'conus_state_basic_info.gpkg')
MSA_BASIC_INFO_CSV = join(rootpath, 'data', 'shapefile', 'CONUS_boundary',
                          'cb_2015_us_cbsa_500k', 'cb_2015_us_cbsa_500k_ard_conus.csv')
MSA_BASIC_INFO_GPKG = join(rootpath, 'data', 'shapefile', 'CONUS_boundary',
                           'cb_2015_us_cbsa_500k', 'cb_2015_us_cbsa_500k_ard_conus.gpkg')

OUTPUT_BASE = join(rootpath, 'results', 'isp_change_stats')
CONUS_OUTPUT_FOLDER = join(OUTPUT_BASE, 'conus_level')
STATE_OUTPUT_FOLDER = join(OUTPUT_BASE, 'state_level')
MSA_OUTPUT_FOLDER = join(OUTPUT_BASE, 'msa_level')

CONUS_OUTPUT_STEM = 'conus_is_area_change_adjust_1988_2020'
STATE_OUTPUT_STEM = 'state_is_area_change_adjust_1988_2020'
MSA_OUTPUT_STEM = 'msa_m1_is_area_change_adjust_1988_2020'

AGGREGATION_YEAR_1 = np.arange(1985, 2022)  # 37 adjacent year pairs: 1985-1986 ... 2021-2022
TARGET_YEAR_PLOT = np.arange(1988, 2021)    # years 1988 ... 2020
TARGET_YEAR_1 = TARGET_YEAR_PLOT[:-1]       # year pairs: year_1 = 1988 ... 2019 (32 rows)

N_ISP_LEVEL = 101
PIXEL_AREA_M2 = 900.0

IS_CHANGE_STAT_COLUMNS = [
    'year_1', 'year_2', 'total_area',
    'is_area_year_1', 'is_area_year_2',
    'count_stable_natural', 'count_stable_is',
    'count_is_expansion', 'count_is_intensification', 'count_is_decline', 'count_is_reversal',
    'area_stable_natural', 'area_stable_is',
    'area_is_expansion', 'area_is_intensification', 'area_is_decline', 'area_is_reversal',
    'total_is_area_change',
]


# ---------------------------------------------------------------------------
# Loading aggregated histograms
# ---------------------------------------------------------------------------
def load_conus_hist_stack():
    """Load the CONUS aggregated IS change histogram stack (37, 101, 101)."""
    # CONUS histogram stack is stored alongside the CONUS output CSV
    filename = join(CONUS_OUTPUT_FOLDER, 'conus_sum_isp_change_stats.npy')
    assert exists(filename), f'{filename} does not exist'
    img = np.load(filename).astype(np.int64)
    assert img.shape == (len(AGGREGATION_YEAR_1), N_ISP_LEVEL, N_ISP_LEVEL), img.shape
    return img, AGGREGATION_YEAR_1


def load_state_hist_stack(state_name, state_short_name):
    """Load and stack the 37 annual IS change histograms of one state."""
    folder = join(STATE_AGG_FOLDER, state_name)
    list_files = [f for f in os.listdir(folder)
                  if f.startswith(f'{state_short_name}_isp_change_stats_') and f.endswith('.npy')]
    assert len(list_files) == len(AGGREGATION_YEAR_1), \
        f'{state_name}: expected {len(AGGREGATION_YEAR_1)} files, found {len(list_files)}'

    dict_file = {}
    for filename in list_files:
        # {STUSPS}_isp_change_stats_{year_1}_{year_2}.npy
        year_1 = int(filename.split('_')[-2])
        year_2 = int(filename.split('_')[-1].replace('.npy', ''))
        assert year_2 == year_1 + 1, filename
        dict_file[year_1] = join(folder, filename)

    assert sorted(dict_file.keys()) == list(AGGREGATION_YEAR_1), \
        f'{state_name}: aggregation years mismatch'

    list_img = []
    for year_1 in AGGREGATION_YEAR_1:
        img = np.load(dict_file[year_1]).astype(np.int64)
        assert img.shape == (N_ISP_LEVEL, N_ISP_LEVEL), (state_name, year_1, img.shape)
        list_img.append(img)

    return np.stack(list_img, axis=0), AGGREGATION_YEAR_1


def load_msa_hist_stack(msa_name):
    """Load the aggregated IS change histogram stack (37, 101, 101) of one MSA."""
    # '/' in MSA names was replaced with '_' when the aggregation files were created
    msa_name_file = msa_name.replace('/', '_')
    filename = join(MSA_AGG_FOLDER, f'{msa_name_file}_isp_change_stats_1985_2021.npy')
    assert exists(filename), f'{filename} does not exist'

    img = np.load(filename).astype(np.int64)
    assert img.shape == (len(AGGREGATION_YEAR_1), N_ISP_LEVEL, N_ISP_LEVEL), \
        (msa_name, img.shape)
    return img, AGGREGATION_YEAR_1


# ---------------------------------------------------------------------------
# Build the raw (unadjusted) IS change summary dataframe from histograms
# ---------------------------------------------------------------------------
def select_target_year_pairs(img_stack, array_year_1):
    """
        Select the year pairs with year_1 in [1988, 2019] (covering 1988-2020)
        and build the corresponding diag-zero histogram stack.
    """
    mask_year = np.isin(array_year_1, TARGET_YEAR_1)
    assert np.count_nonzero(mask_year) == len(TARGET_YEAR_1), \
        f'year pairs mismatch: {array_year_1[mask_year]}'

    img_stack_target = img_stack[mask_year, :, :]
    year_1_target = array_year_1[mask_year]
    assert np.array_equal(year_1_target, TARGET_YEAR_1)
    assert img_stack_target.shape == (len(TARGET_YEAR_1), N_ISP_LEVEL, N_ISP_LEVEL)

    # diag-zero version: diagonal (no IS change) is set to NaN, as in
    # conus_sum_isp_change_stats_diag_zero.npy
    img_stack_diag_zero = img_stack_target.astype(np.float64).copy()
    array_diag = np.arange(N_ISP_LEVEL)
    img_stack_diag_zero[:, array_diag, array_diag] = np.nan

    return year_1_target, img_stack_target, img_stack_diag_zero


def build_is_change_summary_dataframe(year_1_target, img_stack_target):
    """
        Build the raw IS change summary dataframe from the 3D histogram stack.
        Index conventions of the histogram: H[start_isp, end_isp], ISP in 0..100.
    """
    h = img_stack_target.astype(np.int64)
    hf = h.astype(np.float64)
    n_year = h.shape[0]
    assert h.shape == (n_year, N_ISP_LEVEL, N_ISP_LEVEL)

    p = np.arange(N_ISP_LEVEL, dtype=np.float64)
    p1 = p[1:]    # 1..100

    # total area (m2) and IS area (m2)
    total_area = hf.sum(axis=(1, 2)) * PIXEL_AREA_M2
    is_area_year_1 = 9.0 * (hf * p[None, :, None]).sum(axis=(1, 2))
    is_area_year_2 = 9.0 * (hf * p[None, None, :]).sum(axis=(1, 2))

    # pixel counts
    g = h[:, 1:, 1:]    # transitions between two IS pixels (1..100)
    count_stable_natural = h[:, 0, 0]
    count_stable_is = np.einsum('tii->t', g)
    count_is_expansion = h[:, 0, 1:].sum(axis=1)
    count_is_intensification = np.triu(g, 1).sum(axis=(1, 2))
    count_is_decline = np.tril(g, -1).sum(axis=(1, 2))
    count_is_reversal = h[:, 1:, 0].sum(axis=1)

    # IS change areas (m2)
    gf = g.astype(np.float64)
    triu_mask = np.triu(np.ones((N_ISP_LEVEL - 1, N_ISP_LEVEL - 1), dtype=bool), 1)
    tril_mask = np.tril(np.ones((N_ISP_LEVEL - 1, N_ISP_LEVEL - 1), dtype=bool), -1)

    # intensification: start p < end q, area intensity (q - p)
    diff_intensification = np.where(triu_mask, p1[None, :] - p1[:, None], 0.0)
    # decline: start p > end q, area intensity (p - q)
    diff_decline = np.where(tril_mask, p1[:, None] - p1[None, :], 0.0)

    area_stable_natural = count_stable_natural.astype(np.float64) * PIXEL_AREA_M2
    area_stable_is = 9.0 * (np.diagonal(g, axis1=1, axis2=2).astype(np.float64)
                            * p1[None, :]).sum(axis=1)
    area_is_expansion = 9.0 * (hf[:, 0, 1:] * p1[None, :]).sum(axis=1)
    area_is_intensification = 9.0 * (gf * diff_intensification[None, :, :]).sum(axis=(1, 2))
    area_is_decline = 9.0 * (gf * diff_decline[None, :, :]).sum(axis=(1, 2))
    area_is_reversal = 9.0 * (hf[:, 1:, 0] * p1[None, :]).sum(axis=1)

    total_is_area_change = is_area_year_2 - is_area_year_1

    # total area should be constant over years for one region
    assert np.allclose(total_area, total_area[0], rtol=0, atol=1e-6), \
        'total area changes between years'

    # verify the area balance of the four change components
    total_area_change_components = (area_is_expansion + area_is_intensification
                                    - area_is_decline - area_is_reversal)
    assert np.allclose(total_is_area_change, total_area_change_components,
                       rtol=0, atol=1e-3), \
        f'area balance mismatch, max diff: {np.max(np.abs(total_is_area_change - total_area_change_components))}'

    df = pd.DataFrame({
        'year_1': year_1_target.astype(int),
        'year_2': year_1_target.astype(int) + 1,
        'total_area': total_area,
        'is_area_year_1': is_area_year_1,
        'is_area_year_2': is_area_year_2,
        'count_stable_natural': count_stable_natural,
        'count_stable_is': count_stable_is,
        'count_is_expansion': count_is_expansion,
        'count_is_intensification': count_is_intensification,
        'count_is_decline': count_is_decline,
        'count_is_reversal': count_is_reversal,
        'area_stable_natural': area_stable_natural,
        'area_stable_is': area_stable_is,
        'area_is_expansion': area_is_expansion,
        'area_is_intensification': area_is_intensification,
        'area_is_decline': area_is_decline,
        'area_is_reversal': area_is_reversal,
        'total_is_area_change': total_is_area_change,
    })

    assert df.columns.tolist() == IS_CHANGE_STAT_COLUMNS
    return df


def get_adjusted_is_change_dataframe(img_stack, array_year_1, weight_reg_summary):
    """Build the raw dataframe and apply the IS area adjustment."""
    (year_1_target,
     img_stack_target,
     img_stack_diag_zero) = select_target_year_pairs(img_stack, array_year_1)

    df_is_change_sum = build_is_change_summary_dataframe(year_1_target=year_1_target,
                                                         img_stack_target=img_stack_target)

    df_is_change_adjust = generate_adjusted_conus_is_change_dataframe(
        df_is_change_sum_conus_plot=df_is_change_sum,
        weight_reg_summary=weight_reg_summary,
        img_sum_isp_change_stats_diag_zero_conus_plot=img_stack_diag_zero,
    )

    return df_is_change_adjust


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def save_csv(df, output_filename):
    df.to_csv(output_filename, index=False, encoding='utf-8')
    print(f'Saved {output_filename} shape={df.shape}')


def save_gpkg(df, geometry_series, crs, output_filename, layer_name):
    gdf = gpd.GeoDataFrame(df.copy(), geometry=geometry_series.values, crs=crs)
    gdf.to_file(output_filename, driver='GPKG', layer=layer_name)
    print(f'Saved {output_filename} shape={gdf.shape}')


def main():
    os.makedirs(CONUS_OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(STATE_OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(MSA_OUTPUT_FOLDER, exist_ok=True)

    print('Computing weighted regression results ...')
    (x, y, weight_reg_summary) = get_weight_regression_results()
    print('Weighted regression results ready.')

    # ------------------------------------------------------------------
    # 1. CONUS level
    # ------------------------------------------------------------------
    print('\n===== CONUS level =====')
    img_conus, year_conus = load_conus_hist_stack()
    df_conus_adjust = get_adjusted_is_change_dataframe(img_conus, year_conus, weight_reg_summary)
    assert len(df_conus_adjust) == len(TARGET_YEAR_1)
    save_csv(df_conus_adjust, join(CONUS_OUTPUT_FOLDER, f'{CONUS_OUTPUT_STEM}.csv'))

    # ------------------------------------------------------------------
    # 2. State level
    # ------------------------------------------------------------------
    print('\n===== State level =====')
    gdf_state = gpd.read_file(STATE_BASIC_INFO_GPKG)
    assert len(gdf_state) == 49, len(gdf_state)

    list_state_adjust = []
    for i_state in range(len(gdf_state)):
        state_id = gdf_state['id'].values[i_state]
        state_short_name = gdf_state['STUSPS'].values[i_state]
        state_name = gdf_state['NAME'].values[i_state]
        print(f'State {i_state + 1}/{len(gdf_state)}: {state_name}')

        img_stack, year_1_stack = load_state_hist_stack(state_name=state_name,
                                                        state_short_name=state_short_name)
        df_adjust = get_adjusted_is_change_dataframe(img_stack, year_1_stack, weight_reg_summary)

        df_adjust.insert(0, 'NAME', state_name)
        df_adjust.insert(0, 'STUSPS', state_short_name)
        df_adjust.insert(0, 'id', state_id)
        list_state_adjust.append(df_adjust)

    df_state_out = pd.concat(list_state_adjust, ignore_index=True)
    assert len(df_state_out) == len(gdf_state) * len(TARGET_YEAR_1)

    df_state_out.to_csv(join(STATE_OUTPUT_FOLDER, f'{STATE_OUTPUT_STEM}.csv'),
                        index=False, encoding='utf-8')
    print(f'Saved state CSV shape={df_state_out.shape}')

    dict_state_geom = dict(zip(gdf_state['id'].values, gdf_state.geometry.values))
    geometry_state = pd.Series([dict_state_geom[id_value] for id_value in df_state_out['id'].values],
                               name='geometry')
    save_gpkg(df_state_out, geometry_state, crs=gdf_state.crs,
              output_filename=join(STATE_OUTPUT_FOLDER, f'{STATE_OUTPUT_STEM}.gpkg'),
              layer_name=STATE_OUTPUT_STEM)

    # ------------------------------------------------------------------
    # 3. MSA level (M1 only)
    # ------------------------------------------------------------------
    print('\n===== MSA level (M1 only) =====')
    df_msa_basic_info = pd.read_csv(MSA_BASIC_INFO_CSV)
    df_msa_m1 = df_msa_basic_info[df_msa_basic_info['LSAD'] == 'M1'].reset_index(drop=True)
    assert len(df_msa_m1) == 377, len(df_msa_m1)

    gdf_msa = gpd.read_file(MSA_BASIC_INFO_GPKG)
    dict_msa_geom = dict(zip(gdf_msa['id'].values, gdf_msa.geometry.values))

    msa_meta_columns = ['CSAFP', 'CBSAFP', 'AFFGEOID', 'GEOID', 'NAME', 'LSAD',
                        'ALAND', 'AWATER', 'id']

    list_msa_adjust = []
    for i_msa in range(len(df_msa_m1)):
        msa_row = df_msa_m1.iloc[i_msa]
        msa_name = msa_row['NAME']
        print(f'MSA {i_msa + 1}/{len(df_msa_m1)}: {msa_name}')

        img_stack, year_1_stack = load_msa_hist_stack(msa_name=msa_name)
        df_adjust = get_adjusted_is_change_dataframe(img_stack, year_1_stack, weight_reg_summary)

        for column in reversed(msa_meta_columns):
            df_adjust.insert(0, column, msa_row[column])
        list_msa_adjust.append(df_adjust)

    df_msa_out = pd.concat(list_msa_adjust, ignore_index=True)
    assert len(df_msa_out) == len(df_msa_m1) * len(TARGET_YEAR_1)

    df_msa_out.to_csv(join(MSA_OUTPUT_FOLDER, f'{MSA_OUTPUT_STEM}.csv'),
                      index=False, encoding='utf-8')
    print(f'Saved MSA CSV shape={df_msa_out.shape}')

    geometry_msa = pd.Series([dict_msa_geom[id_value] for id_value in df_msa_out['id'].values],
                             name='geometry')
    save_gpkg(df_msa_out, geometry_msa, crs=gdf_msa.crs,
              output_filename=join(MSA_OUTPUT_FOLDER, f'{MSA_OUTPUT_STEM}.gpkg'),
              layer_name=MSA_OUTPUT_STEM)

    print('\nAll done.')


if __name__ == '__main__':
    main()
