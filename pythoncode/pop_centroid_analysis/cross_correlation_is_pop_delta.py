"""The population and impervious surface growth-share lead/lag analysis.

Panel a: cross-state lagged correlation between the state shares of IS area
increase and the state shares of population increase. Lag k is scanned over
-6 to +6 years; the lag at the correlation peak indicates how the IS response
follows population growth.
Panel b: the same analysis at the MSA level, with the spatial unit changed
from states to MSAs.

Implementation notes:
  1) IS area is the accuracy-adjusted IS area (bias-corrected with the
     weighted regression from the accuracy assessment). It is stored in
     results/isp_change_stats as annual-pair tables; here it is reshaped into
     an annual unit-by-year panel and converted from m2 to km2.
  2) Only the growth-share lead/lag part is retained (no between-unit
     centroid-shift analysis).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Global font and font size settings
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.size'] = 15
plt.rcParams['axes.unicode_minus'] = False

# Repository root (code_for_publication)
ROOT = Path(__file__).resolve().parents[2]
YEARS = list(range(1988, 2021))
OUT = ROOT / 'results' / 'conus_is_population'
OUT.mkdir(parents=True, exist_ok=True)


def load_adjusted_is_area(level):
    """Load accuracy-adjusted IS area as a unit-by-year panel (km^2).

    The source table stores sequential annual pairs (year_1, year_2) with
    adjusted IS areas for both endpoints. The first year of every pair and
    the final year provide the complete annual panel.

    :param level: 'state' or 'msa'
    :return: DataFrame indexed by unit identifier, columns are years 1988-2020
    """
    stats_dir = ROOT / 'results' / 'isp_change_stats'

    if level == 'state':
        f = (stats_dir / 'state_level'
             / 'state_is_area_change_adjust_cluster_1988_2020.csv')
        g = pd.read_csv(f)
        g = g[g['STUSPS'] != 'DC'].reset_index(drop=True)   # exclude DC (not a state)
        idx = g['STUSPS']
    elif level == 'msa':
        f = (stats_dir / 'msa_level'
             / 'msa_m1_is_area_change_adjust_cluster_1988_2020.csv')
        g = pd.read_csv(f)
        g = g[g['LSAD'] == 'M1'].reset_index(drop=True)     # keep M1-level MSAs only
        idx = g['CBSAFP'].astype(str).str.zfill(5)
        idx.name = 'CBSAFP'
    else:
        raise ValueError(f"Unknown level: {level!r}; expected 'state' or 'msa'")

    year_1 = g['year_1'].astype(int)
    year_2 = g['year_2'].astype(int)

    # Start year of each annual pair
    first = pd.DataFrame({
        'unit': idx.values,
        'year': year_1.values,
        'area': g['is_area_year_1_adjust'].to_numpy(float),
    })

    # End year of the final pair for each unit
    last_mask = year_1 == year_1.groupby(idx.values).transform('max')
    last = pd.DataFrame({
        'unit': idx.values[last_mask.values],
        'year': year_2.values[last_mask.values],
        'area': g['is_area_year_2_adjust'].to_numpy(float)[last_mask.values],
    })

    long = pd.concat([first, last], ignore_index=True)
    A = long.pivot(index='unit', columns='year', values='area').reindex(columns=YEARS)
    if long.duplicated(['unit', 'year']).any() or A.isna().any().any():
        raise ValueError('Incomplete or duplicated annual IS panel')

    A.index.name = idx.name
    return A / 1e6                                          # m2 -> km2


def demean_shares(A, P):
    """Compute demeaned annual growth shares dA and dP.

    Returns two DataFrames with units as rows and years 1989-2020 as columns.
    dA: unit share of total IS area increment minus each unit's long-term mean;
    dP: same for population (removes static size effects).
    """
    gA = A.diff(axis=1).loc[:, 1989:2020]                   # annual increments per unit
    gP = P.diff(axis=1).loc[:, 1989:2020]
    sA = gA / gA.sum()                                      # shares of total increments
    sP = gP / gP.sum()
    dA = sA.sub(sA.mean(axis=1), axis=0)                    # subtract unit long-term mean
    dP = sP.sub(sP.mean(axis=1), axis=0)
    return dA, dP


def lag_pairs(dA, dP, k):
    """Align dA(t) with dP(t+k) at lag k and return a pooled two-column DataFrame.

    All unit-by-year pairs are stacked into one table.
    """
    xs, ys = [], []
    for t in dA.columns:
        t2 = t + k
        if t2 in dP.columns:
            xs.append(dA[t].to_numpy())
            ys.append(dP[t2].to_numpy())
    return pd.DataFrame({'dA': np.concatenate(xs), 'dP': np.concatenate(ys)})


def share_corr(A, P, lags=range(-6, 7)):
    """Cross-unit correlation between IS share(t) and population share(t+k).

    Correlations are computed within each year and then averaged across years.

    :param A: unit-by-year IS area (absolute values, arbitrary unit)
    :param P: unit-by-year population (arbitrary unit)
    """
    dA, dP = demean_shares(A, P)

    rows = []
    for k in lags:
        rs = [np.corrcoef(dA[t], dP[t + k])[0, 1]
              for t in range(1989, 2021) if 1989 <= t + k <= 2020]
        rows.append((k, np.mean(rs), len(rs)))
    return pd.DataFrame(rows, columns=['k', 'r', 'n'])


def plot_share_corr(ax, res, color, title):
    """Plot the growth-share lag correlation curve."""
    ax.plot(res['k'], res['r'], '-o', color=color, markersize=8)
    ax.axvline(0, color='0.6', lw=1.2)

    k_peak = res.loc[res['r'].idxmax(), 'k']
    ax.axvline(k_peak, color='#d62728', ls='--', lw=1)

    ax.set_xlabel('Lag k (years)', fontsize=21)
    ax.set_ylabel('Cross-unit correlation', fontsize=21)
    ax.set_title(title, fontsize=20)
    ax.tick_params(labelsize=17)


def plot_share_scatter(ax, dA, dP, k, color='k'):
    """Scatter plot of dA(t) versus dP(t+k) at lag k (pooled unit-years)."""
    pairs = lag_pairs(dA, dP, k)
    r = np.corrcoef(pairs['dP'], pairs['dA'])[0, 1]
    ax.scatter(pairs['dP'], pairs['dA'], s=12, color=color, alpha=0.6, edgecolors='none')
    ax.axhline(0, color='0.6', lw=0.6)
    ax.axvline(0, color='0.6', lw=0.6)
    ax.set_title(f'k = {k:+d}   r = {r:.2f}', fontsize=14)
    ax.tick_params(labelsize=10)
    ax.set_xlabel('dP(t+k)', fontsize=11)
    ax.set_ylabel('dA(t)', fontsize=11)


def load_state_population():
    """Load annual state population (1988-2020) from BEA SAINC1.

    SAINC1 is the state annual personal income and population table. Only
    LineCode 2 (population, persons) and five-digit state totals ending in
    '000' are retained. State names are mapped to USPS abbreviations with
    the state IS statistics table so that the panel aligns with IS area.

    :return: DataFrame indexed by STUSPS, columns are years 1988-2020
    """
    f = (ROOT / 'data' / 'socio_economic' / 'state_level' / 'SAINC'
         / 'SAINC1__ALL_AREAS_1929_2023.csv')
    raw = pd.read_csv(f, encoding='latin1')
    raw.columns = [str(c).strip() for c in raw.columns]
    for col in ('GeoFIPS', 'GeoName'):
        raw[col] = (raw[col].fillna('').astype(str)
                    .str.replace('"', '', regex=False).str.strip())

    # LineCode may be parsed as float (e.g. 2 -> '2.0') when the column
    # contains non-numeric entries, so compare numerically.
    line_code = pd.to_numeric(raw['LineCode'], errors='coerce')
    g = raw[line_code == 2].copy()
    # State totals only (exclude the US total and BEA region aggregates)
    is_state = (g['GeoFIPS'].str.fullmatch(r'\d{2}000')
                & (g['GeoFIPS'] != '00000'))
    g = g[is_state].copy()
    g['GeoName'] = g['GeoName'].str.replace(r'\s*\*$', '', regex=True)

    state_lookup = pd.read_csv(
        ROOT / 'results' / 'isp_change_stats' / 'state_level'
        / 'state_is_area_change_adjust_cluster_1988_2020.csv')
    name2st = state_lookup.drop_duplicates('NAME').set_index('NAME')['STUSPS']
    g['STUSPS'] = g['GeoName'].map(name2st)

    P = g.dropna(subset=['STUSPS']).drop_duplicates('STUSPS').set_index('STUSPS')
    P = P[[str(y) for y in YEARS]].apply(
        lambda s: pd.to_numeric(s.astype(str).str.replace(',', '', regex=False),
                                errors='coerce'))
    P.columns = YEARS
    return P


if __name__ == '__main__':

    # ---------- 1. Local data (accuracy-adjusted IS) ----------
    A = load_adjusted_is_area('state')                      # state adjusted IS area (km^2)

    # State population from BEA SAINC1 (identical to the state totals stored
    # in the annual state population centroid shapefile)
    P = load_state_population()
    P = P.loc[A.index, YEARS]                               # align with A

    # ---------- 1b. MSA-level data ----------
    A_msa = load_adjusted_is_area('msa')                    # MSA adjusted IS area (km^2)

    # MSA population (BEA CAINC1, 1969-2023), aligned by CBSAFP
    msa_pop_csv = (ROOT / 'data' / 'socio_economic' / 'MSA_level'
                   / 'MSA_population.csv')
    msa_pop = pd.read_csv(msa_pop_csv, encoding='latin1', skiprows=5,
                          dtype={'GeoFips': str})
    msa_pop['GeoFips'] = (msa_pop['GeoFips'].fillna('').astype(str)
                          .str.strip().str.zfill(5))
    msa_pop = msa_pop[msa_pop['GeoFips'].str.fullmatch(r'\d{5}')]
    msa_pop = msa_pop.drop_duplicates('GeoFips').set_index('GeoFips')
    P_msa = msa_pop[[str(y) for y in YEARS]].apply(pd.to_numeric, errors='coerce')
    P_msa.columns = YEARS

    # Align and drop MSAs with missing population values
    common = A_msa.index.intersection(P_msa.index)
    A_msa = A_msa.loc[common]
    P_msa = P_msa.loc[common].dropna()
    A_msa = A_msa.loc[P_msa.index]

    # ---------- 2. Cross-state / cross-MSA share lag correlations (panels a, b) ----------
    res = share_corr(A, P)                                  # state level, demeaned shares
    res_msa = share_corr(A_msa, P_msa)                      # MSA level

    # ---------- 2b. Demeaned shares and pooled correlations by lag ----------
    dA, dP = demean_shares(A, P)
    dA_msa, dP_msa = demean_shares(A_msa, P_msa)

    print('\npooled correlation of dA(t) vs dP(t+k) by lag (state level):')
    for k in range(-6, 7):
        p = lag_pairs(dA, dP, k)
        r = np.corrcoef(p['dP'], p['dA'])[0, 1]
        print(f'  k={k:+d}: r={r:.4f}, n={len(p)}')

    # ---------- 3. Plot lead/lag curves ----------
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    plot_share_corr(axes[0], res, color='k',
                    title='(a) Growth-share lead/lag (state)')
    plot_share_corr(axes[1], res_msa, color='#2ca02c',
                    title='(b) Growth-share lead/lag (MSA)')

    fig.tight_layout()
    plt.show()

    # ---------- 4. Result summary ----------
    # print('saved:', out_png)
    print('\nlead/lag correlation (demeaned shares), state level '
          f'(n_states={len(A)}):')
    print(res.to_string(index=False))
    print(f'\nlead/lag correlation (demeaned shares), MSA level (n_msa={len(A_msa)}):')
    print(res_msa.to_string(index=False))

    # ---------- 5. Scatter plots of dA versus dP across lags ----------
    lags = range(-6, 7)
    fig2, axes2 = plt.subplots(3, 5, figsize=(22, 13))
    for ax, k in zip(axes2.ravel(), lags):
        plot_share_scatter(ax, dA, dP, k)
    for ax in axes2.ravel()[len(lags):]:
        ax.axis('off')                                      # hide unused subplots
    fig2.suptitle('State level: dA(t) vs dP(t+k) across lags', fontsize=22)
    fig2.tight_layout()
    plt.show()

    lags = range(-6, 7)
    fig2, axes2 = plt.subplots(3, 5, figsize=(22, 13))
    for ax, k in zip(axes2.ravel(), lags):
        plot_share_scatter(ax, dA_msa, dP_msa, k)
    for ax in axes2.ravel()[len(lags):]:
        ax.axis('off')                                      # hide unused subplots
    fig2.suptitle('MSA level: dA(t) vs dP(t+k) across lags', fontsize=22)
    fig2.tight_layout()
    plt.show()
