"""Calculate annual state and CONUS population centers from county data.

County centers are fixed at their 2010 Census population centers. Annual
population changes therefore move only the state/CONUS weighted centers.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


ROOTPATH = Path(__file__).resolve().parents[2]
DIR_POP = ROOTPATH / 'data' / 'census' / 'population_center'
COUNTY_SHP = (DIR_POP / 'county_population_centroid' /
              'county_population_centroid.shp')
POP_CSV = (ROOTPATH / 'data' / 'socio_economic' / 'county_level' / 'CAINC1' /
           'CAINC1__ALL_AREAS_1969_2023.csv')
STATE_OUTPUT = (DIR_POP / 'state_population_centroid' /
                'state_population_centroid_annual_manual.shp')
CONUS_OUTPUT = (DIR_POP / 'conus_population_centroid' /
                'conus_population_centroid_annual_manual.shp')
YEARS = list(range(1988, 2021))
YEAR_COLUMNS = [str(year) for year in YEARS]

# BEA reports these Virginia counties/independent cities as combined areas.
VA_COMBINED = {
    '51019': ('51019', '51515'),
    '51901': ('51003', '51540'),
    '51903': ('51005', '51580'),
    '51907': ('51015', '51790', '51820'),
    '51911': ('51031', '51680'),
    '51913': ('51035', '51640'),
    '51918': ('51053', '51570', '51730'),
    '51919': ('51059', '51600', '51610'),
    '51921': ('51069', '51840'),
    '51923': ('51081', '51595'),
    '51929': ('51089', '51690'),
    '51931': ('51095', '51830'),
    '51933': ('51121', '51750'),
    '51939': ('51143', '51590'),
    '51941': ('51149', '51670'),
    '51942': ('51153', '51683', '51685'),
    '51944': ('51161', '51775'),
    '51945': ('51163', '51530', '51678'),
    '51947': ('51165', '51660'),
    '51949': ('51175', '51620'),
    '51951': ('51177', '51630'),
    '51953': ('51191', '51520'),
    '51955': ('51195', '51720'),
    '51958': ('51199', '51735'),
}


def load_county_centers():
    """Load the fixed 2010 county population centers."""
    counties = gpd.read_file(COUNTY_SHP)
    counties = counties[counties['year'] == 2010].copy().reset_index(drop=True)
    counties['fips'] = counties['fips'].astype(str).str.zfill(5)
    counties['statefp'] = counties['fips'].str[:2]
    if len(counties) != 3109 or counties['fips'].duplicated().any():
        raise ValueError('Unexpected 2010 county center records')
    return counties


def load_annual_population(counties):
    """Extract BEA population using the same wide-table logic as CAINC1."""
    raw = pd.read_csv(POP_CSV, encoding='latin1')
    source = raw[raw['LineCode'] == 2].copy()
    source['fips'] = (source['GeoFIPS'].str.replace('"', '', regex=False)
                      .str.strip())
    source = source.set_index('fips')
    source[YEAR_COLUMNS] = source[YEAR_COLUMNS].apply(
        pd.to_numeric, errors='coerce')

    population = source.reindex(counties['fips'])[YEAR_COLUMNS].copy()
    census_population = counties.set_index('fips')['population']

    # Split combined areas with fixed 2010 Census population shares.
    for combined_fips, members in VA_COMBINED.items():
        members = list(members)
        shares = census_population.loc[members].astype(float)
        shares = shares / shares.sum()
        combined_pop = source.loc[combined_fips, YEAR_COLUMNS].to_numpy(float)
        population.loc[members, YEAR_COLUMNS] = (
            shares.to_numpy()[:, None] * combined_pop[None, :])

    # Shannon County (2010 FIPS) corresponds to BEA's Oglala Lakota record.
    population.loc['46113', YEAR_COLUMNS] = source.loc[
        '46102', YEAR_COLUMNS].to_numpy(float)

    # Split the 1988 Shawano+Menominee total using their 1989 shares.
    wi_counties = ['55078', '55115']
    shares_1989 = population.loc[wi_counties, '1989'].astype(float)
    shares_1989 = shares_1989 / shares_1989.sum()
    population.loc[wi_counties, '1988'] = (
        shares_1989 * source.loc['55901', '1988']).to_numpy()

    # Parent counties already include future Broomfield before 2002.
    # Zero Broomfield weight avoids double counting and preserves total population.
    early_years = [str(year) for year in range(1988, 2002)]
    population.loc['08014', early_years] = 0.0

    if population.isna().any().any() or (population < 0).any().any():
        raise ValueError('Missing or negative annual county population remains')
    return population


def calculate_annual_centers(counties, population):
    """Apply the Census mean-center formula independently to each year."""
    lat = counties['latitude'].to_numpy(float)
    lon = counties['longitude'].to_numpy(float)
    cos_lat = np.cos(np.radians(lat))
    records = []

    for year in YEARS:
        weights = population.loc[counties['fips'], str(year)].to_numpy(float)
        total_population = weights.sum()
        records.append({
            'year': year,
            'population': int(round(total_population)),
            'n_county': int(np.count_nonzero(weights)),
            'latitude': float(np.sum(weights * lat) / total_population),
            'longitude': float(np.sum(weights * lon * cos_lat) /
                               np.sum(weights * cos_lat)),
        })
    return pd.DataFrame(records)


def write_points(df, output_path):
    """Write annual centers as WGS84 point shapefiles."""
    points = gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df['longitude'], df['latitude']),
        crs='EPSG:4326')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    points.to_file(output_path, driver='ESRI Shapefile')
    print(f'Wrote {len(points)} records: {output_path}')


def main():
    counties = load_county_centers()
    population = load_annual_population(counties)

    state_results = []
    for statefp, state_counties in counties.groupby('statefp', sort=True):
        result = calculate_annual_centers(state_counties, population)
        result.insert(0, 'name', state_counties['state_name'].iloc[0])
        result.insert(0, 'fips', statefp)
        state_results.append(result)
    state_results = pd.concat(state_results, ignore_index=True)

    conus_results = calculate_annual_centers(counties, population)
    conus_results = conus_results.rename(columns={'population': 'pop_conus'})

    write_points(state_results, STATE_OUTPUT)
    write_points(conus_results, CONUS_OUTPUT)


if __name__ == '__main__':
    main()
