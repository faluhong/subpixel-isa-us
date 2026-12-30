"""
Structural-break and interrupted time-series (ITS) analysis of the CONUS IS time series.

This script extends the original mean-shift HAC Wald profile with two additional pieces
that strengthen the identification of the 2008 financial crisis as a structural break:

  1. sup-Wald structural-break test (mean-shift and trend-shift models), with
     Newey-West HAC standard errors and an AR(1) bootstrap p-value;
  2. interrupted time-series (segmented) regression with level and slope shifts at
     2008, estimated with Newey-West HAC standard errors and, as a robustness check,
     AR(1) errors via GLSAR.

The original mean-shift HAC Wald profile (the figure) is retained. The added analyses
follow the revision scripts a10_breaks.py, a10b_breaks.py and a20_share_break.py, but
are kept self-contained here.

Data
----
    results/isp_change_stats/conus_level/conus_is_area_change_adjust_cluster_1988_2020.csv
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

# Use Arial for all figure text (manuscript requirement)
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['text.color'] = 'black'
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['axes.labelcolor'] = 'black'
plt.rcParams['xtick.color'] = 'black'
plt.rcParams['ytick.color'] = 'black'

# --- constants --------------------------------------------------------------
BREAK_YEAR = 2008        # crisis year (the last pre-break year)
FIRST_POST_YEAR = 2009   # first year of the post-break regime
TRIM = 0.15              # fraction trimmed at each end of the candidate-break range
HAC_LAGS = 2             # Newey-West / HAC lag order for the Wald and ITS regressions
BOOT_B = 2000            # number of AR(1) bootstrap replications
BOOT_SEED = 1

# Project root (the 'code_for_publication' folder) and input data
ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = (ROOT / 'results' / 'isp_change_stats' / 'conus_level'
             / 'conus_is_area_change_adjust_cluster_1988_2020.csv')


def design(k, n, model='mean'):
    """Build the design matrix and the break-coefficient indices for a candidate break.

    model='mean'  -> a level (mean) shift:  y = a + d*1[t>=k]
    model='trend' -> a level + slope shift: y = a + b*t + d*1[t>=k] + e*(t-k)*1[t>=k]
    """
    t = np.arange(n)
    D = (t >= k).astype(float)
    if model == 'mean':
        return np.column_stack([np.ones(n), D]), [1]
    return np.column_stack([np.ones(n), t, D, D * (t - k)]), [2, 3]


def wald_hac(y, k, model='mean', lags=HAC_LAGS):
    """HAC (Newey-West) Wald statistic for a break at index k.

    Normalised by the number of break coefficients so the mean-shift and trend-shift
    models are directly comparable."""
    n = len(y)
    X, idx = design(k, n, model)
    m = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    b = m.params[idx]
    V = m.cov_params()[np.ix_(idx, idx)]
    return float(b @ np.linalg.solve(V, b)) / len(idx), m


def sup_wald_profile(y, model='mean', lags=HAC_LAGS, trim=TRIM):
    """sup-Wald profile over the candidate-break range (trimmed at each end).

    Returns {candidate index k: HAC Wald statistic}."""
    n = len(y)
    lo = int(np.floor(trim * n))
    hi = n - lo
    return {k: wald_hac(y, k, model, lags)[0] for k in range(lo, hi)}


def ar1_boot_p(y, kb, model='mean', lags=HAC_LAGS, trim=TRIM, B=BOOT_B, seed=BOOT_SEED):
    """AR(1) bootstrap p-value for the sup-Wald statistic at the best break index kb.

    Residuals are drawn from the fitted break model; the bootstrap DGP is the no-break
    model plus AR(1) noise (matching a10b_breaks.py)."""
    n = len(y)
    Wobs = sup_wald_profile(y, model, lags, trim)[kb]
    X1, _ = design(kb, n, model)
    r1 = sm.OLS(y, X1).fit().resid
    rho = np.corrcoef(r1[:-1], r1[1:])[0, 1]
    sig = np.std(r1[1:] - rho * r1[:-1], ddof=1)
    t = np.arange(n)
    X0 = np.ones((n, 1)) if model == 'mean' else np.column_stack([np.ones(n), t])
    b0 = np.linalg.lstsq(X0, y, rcond=None)[0]
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(B):
        e = np.zeros(n)
        e[0] = rng.normal(0, sig / np.sqrt(max(1 - rho ** 2, 1e-3)))
        for i in range(1, n):
            e[i] = rho * e[i - 1] + rng.normal(0, sig)
        yb = X0 @ b0 + e
        if max(sup_wald_profile(yb, model, lags, trim).values()) >= Wobs:
            cnt += 1
    return (cnt + 1) / (B + 1), rho


def its_segmented(y, years, break_year=BREAK_YEAR, first_post=FIRST_POST_YEAR, lags=HAC_LAGS):
    """Interrupted time-series (segmented) regression with level and slope shifts.

    y = a + b*t + c*post + d*(t - break_year)*post, with t = years - years.min().
    The post indicator turns on at first_post (2009); the slope-shift term is counted
    from break_year (2008).

    Returns (HAC fit, GLSAR AR(1) fit, estimated AR(1) rho)."""
    t = years - years.min()
    post = (years >= first_post).astype(float)
    time_since = np.where(post > 0, years - break_year, 0.0)

    X = sm.add_constant(np.column_stack([t, post, time_since]))

    hac = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': lags})

    glsar_model = sm.GLSAR(y, X, rho=1)
    glsar = glsar_model.iterative_fit(maxiter=50)
    rho = float(np.ravel(glsar_model.rho)[0])

    return hac, glsar, rho


def plot_its(y, years, hac_fit, break_year=BREAK_YEAR, first_post=FIRST_POST_YEAR,
             title=None,
             bbox_to_anchor=(0.4, 1.0)):
    """Interrupted time-series figure (publication style, two regimes).

    Draws, for a single series, the pieces that make the 2008 break visible:

      * grey bars                     : annual net IS growth (observed data)
      * solid red line                : fitted ITS trend (pre- and post-break segments)
      * dotted red line               : pre-crisis trend extrapolated (counterfactual)
      * orange dashed vertical line   : break point (between break_year and first_post)
      * blue horizontal segments      : period-mean level

    The segmented model is ``y = a + b*t + c*post + d*(t - t_break)*post`` with
    ``t = years - years.min()``, so the fitted trend is

        pre  (t <= t_break):  a + b*t
        post (t >  t_break):  a + b*t + c + d*(t - t_break)

    ``c`` is the *level* shift (the immediate, discontinuous change in growth at the
    break) and ``b`` / ``b + d`` are the pre / post *trend* slopes.  For net IS growth
    ``c ~ -764.7 km2/yr``, i.e. the "765" level drop referred to in the paper.
    """
    t = years - years.min()
    t_break = break_year - years.min()

    a, b, c, d = hac_fit.params[:4]

    fig, ax = plt.subplots(figsize=(5.5, 4))

    pre_mask = years <= break_year
    post_mask = years >= first_post

    # observed annual net IS growth
    ax.bar(years, y, color='0.82', edgecolor='0.65', lw=0.4, zorder=2,
           label='Annual net IS growth')

    # fitted ITS trend (solid red, two segments)
    y_pre = a + b * t[pre_mask]
    y_post = a + b * t[post_mask] + c + d * (t[post_mask] - t_break)
    ax.plot(years[pre_mask], y_pre, color='#d62728', lw=1.8, zorder=4,
            label='Interrupted time-series fit')
    ax.plot(years[post_mask], y_post, color='#d62728', lw=1.8, zorder=4)

    # counterfactual: pre-crisis trend extrapolated (dotted red)
    y_counter = a + b * t[post_mask]
    ax.plot(years[post_mask], y_counter, color='#d62728', lw=1.3, ls='--', zorder=4,
            label='Pre-crisis trend extrapolated')

    # break point
    ax.axvline(break_year, color='orange', ls='--', lw=2.5, zorder=3)

    # period-mean level lines (blue)
    for i, (lo, hi) in enumerate([(years.min(), break_year), (first_post, years.max())]):
        seg = y[(years >= lo) & (years <= hi)]
        mu = seg.mean()
        ax.plot([lo, hi], [mu, mu], color='#1f77b4', lw=1.4, zorder=5,
                label='Period-mean level' if i == 0 else None)

    ax.set_xlabel('End year of annual change interval')
    ax.set_ylabel(r'IS growth (km$^2$ yr$^{-1}$)')
    ax.xaxis.set_major_locator(plt.MultipleLocator(2))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{int(x) % 100:02d}'))
    ax.set_xlim(years.min() - 0.7, years.max() + 0.7)
    ax.set_ylim(0, max(y.max(), y_post.max(), y_counter.max()) * 1.12)
    ax.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=bbox_to_anchor)
    if title:
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    return fig, ax


def plot_wald_profile(s, years, candidate_years, series,
                      critical_value=8.68, break_year=FIRST_POST_YEAR):
    """Mean-shift HAC Wald profile figure for all series.

    Parameters
    ----------
    s : pandas.DataFrame
        IS change statistics indexed by ``year_2``.
    years : ndarray
        Years corresponding to the rows of ``s``.
    candidate_years : ndarray
        Years at which a candidate break is evaluated (trimmed range).
    series : dict
        ``{name: (column, color, marker)}`` mapping used for plotting.
    critical_value : float
        Horizontal dashed line for the 5% critical value.
    break_year : float
        Vertical dashed line for the break year.

    Returns
    -------
    (fig, ax, best_break) where ``best_break`` maps each series name to the year
    maximising the mean-shift HAC Wald statistic.
    """
    fig_wald, ax_wald = plt.subplots(figsize=(5.5, 4))
    best_break = {}
    for name, (column, color, marker) in series.items():
        y = s[column].to_numpy(dtype=float) / 1e6
        W = sup_wald_profile(y, model='mean')
        ax_wald.plot(candidate_years, list(W.values()), ls='-', marker=marker, ms=5,
                     color=color, lw=1.5, label=name)
        best_break[name] = int(years[max(W, key=W.get)])

    ax_wald.axhline(critical_value, color='0.4', ls='--', lw=1)
    ax_wald.text(candidate_years[0], 11, '5% critical value', fontsize=11)
    ax_wald.axvline(break_year, color='orange', lw=2.5, ls='--')
    ax_wald.set_xlabel('Candidate year of post-break')
    ax_wald.set_ylabel('HAC Wald statistic')
    ax_wald.xaxis.set_major_locator(plt.MultipleLocator(2))
    ax_wald.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{int(x) % 100:02d}'))
    ax_wald.legend(frameon=False, fontsize=10, loc='upper left', bbox_to_anchor=(0.2, 1.0))
    fig_wald.tight_layout()
    return fig_wald, ax_wald, best_break


if __name__ == '__main__':

    # Use adjusted IS changes and convert square metres to square kilometres
    s = pd.read_csv(DATA_FILE, index_col='year_2')
    years = s.index.to_numpy()

    series = {
        'Net IS growth': ('total_is_area_change_adjust', '#363737', 'X'),
        'Expansion': ('area_is_expansion_adjust', '#e50000', 'o'),
        'Intensification': ('area_is_intensification_adjust', '#9f28eb', 's'),
    }

    n = len(years)
    lo = int(np.floor(TRIM * n))
    hi = n - lo
    candidate_years = years[lo:hi]

    # ---- (1) sup-Wald structural-break test ---------------------------------
    print('=' * 78)
    print('sup-Wald structural-break test (Newey-West HAC, AR(1) bootstrap p-value)')
    print('=' * 78)
    sw_rows = []
    for name, (column, *_) in series.items():
        y = s[column].to_numpy(dtype=float) / 1e6
        for model in ['mean', 'trend']:
            W = sup_wald_profile(y, model=model)
            kb = max(W, key=W.get)
            p, rho = ar1_boot_p(y, kb, model=model)
            idx_2009 = int(np.flatnonzero(years == FIRST_POST_YEAR)[0])
            sw_rows.append(dict(
                series=name,
                model=model,
                break_first_post_year=int(years[kb]),
                supWald_HAC=round(W[kb], 1),
                W_at_2009=round(W.get(idx_2009, np.nan), 1),
                rho=round(rho, 2),
                p_ar1_boot=round(p, 4),
            ))
            print(sw_rows[-1])
    # pd.DataFrame(sw_rows).to_csv(OUT_CSV, index=False)

    # ---- (2) ITS segmented regression ----------------------------------------
    print()
    print('=' * 78)
    print('Interrupted time-series (segmented) regression, level + slope shift at 2008')
    print('=' * 78)
    its_rows = []
    for name, (column, *_) in series.items():
        y = s[column].to_numpy(dtype=float) / 1e6
        hac, glsar, rho = its_segmented(y, years)
        its_rows.append(dict(
            series=name,
            pre_slope=round(hac.params[1], 3),
            level=round(hac.params[2], 1),
            level_se=round(hac.bse[2], 1),
            level_p=float('%.3g' % hac.pvalues[2]),
            slope_chg=round(hac.params[3], 3),
            slope_chg_p=float('%.3g' % hac.pvalues[3]),
            glsar_level=round(glsar.params[2], 1),
            glsar_level_p=float('%.3g' % glsar.pvalues[2]),
            rho=round(rho, 2),
        ))
        print(its_rows[-1])
    # pd.DataFrame(its_rows).to_csv(OUT_CSV, index=False)

    # ---- (3) mean-shift HAC Wald profile (figure) ----------------------------
    fig_wald, ax_wald, best_break = plot_wald_profile(s, years, candidate_years, series)
    plt.show()

    print()
    print('Best (mean-shift) break year by series:', best_break)

    # ---- (4) ITS figure (level + trend around the 2008 break) --------------
    print()
    print('=' * 78)
    print('ITS figure: net IS growth with fitted level + trend around the 2008 break')
    print('=' * 78)
    name = 'Net IS growth'
    column = series[name][0]
    y_its = s[column].to_numpy(dtype=float) / 1e6
    hac_its, _, _ = its_segmented(y_its, years)
    # The level-shift coefficient (hac_its.params[2]) is the immediate drop in net
    # IS growth at the break: |c| = 764.7 km2/yr -> the "765" level change.
    print('level shift c =', round(hac_its.params[2], 1), 'km2/yr  (|c| ~ 765)')
    print('pre slope  b =', round(hac_its.params[1], 3), ' km2/yr per year')
    print('post slope b+d =', round(hac_its.params[1] + hac_its.params[3], 3),
          ' km2/yr per year')

    fig_its, _ = plot_its(y_its, years, hac_its, bbox_to_anchor=(0.1, 1.0))
    plt.show()
