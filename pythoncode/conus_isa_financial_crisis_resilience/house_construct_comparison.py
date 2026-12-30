"""Compare US housing starts/completions around the 2008 financial crisis."""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings("ignore", message="Cannot parse header or footer")
ROOT = Path(__file__).resolve().parents[2]  # project root, relative to this script
PYTHONCODE = ROOT / "pythoncode"
if str(PYTHONCODE) not in sys.path:
    sys.path.insert(0, str(PYTHONCODE))

DATA = ROOT / "data" / "census" / "house_construction"
IS_DATA = (ROOT / "results" / "isp_change_stats" / "conus_level" /
           "conus_is_area_change_adjust_cluster_1988_2020.csv")
PERIODS = {"2006-2008": (2006, 2008), "2009-2011": (2009, 2011),
           "2018-2020": (2018, 2020)}
IS_WINDOWS = {"pre": (2005, 2008), "post": (2008, 2011),
              "recovery": (2017, 2020)}
IS_COLUMNS = {"IS expansion": "area_is_expansion_adjust",
              "IS intensification": "area_is_intensification_adjust"}


def read_annual(filename, name):
    """US annual totals (thousands of units), 1959 onward, from the 'Annual' sheet."""
    df = pd.read_excel(DATA / filename, sheet_name="Annual", header=None,
                       skiprows=6, usecols=[0, 1], names=["year", name])
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    return df[df["year"].between(1988, 2020)].set_index("year")[name]


def load_housing_data():
    """Read US annual housing starts and completions (1988-2020)."""
    series = [("Starts", "starts_cust.xlsx"),
              ("Completions", "comps_cust.xlsx")]
    data = pd.concat([read_annual(filename, name) for name, filename in series],
                     axis=1)
    data.index = data.index.astype(int)
    return data


def load_conus_annual_is():
    """Build the CONUS annual IS area series (m^2) from the conus_level CSV."""
    df = pd.read_csv(IS_DATA)
    years = list(range(1988, 1988 + len(df) + 1))
    is_area = pd.concat([df["is_area_year_1_adjust"],
                         df["is_area_year_2_adjust"].iloc[-1:]])
    return pd.Series(is_area.to_numpy(), index=years, name="is_area")


def calculate_growth_rate(annual_is, start, end):
    """Mean annual IS area change (km^2/year) between two years."""
    return (annual_is.loc[end] - annual_is.loc[start]) / (end - start) / 1e6


def read_is_reduction_recovery():
    """Calculate CONUS IS percentages using adjusted Annual IS and change types."""
    annual_is = load_conus_annual_is()
    annual_rates = {
        period: calculate_growth_rate(annual_is, start, end)
        for period, (start, end) in IS_WINDOWS.items()
    }
    pre_rate = annual_rates["pre"]
    net_stats = pd.DataFrame({
        "Reduction (%)": [(annual_rates["post"] - pre_rate) / pre_rate * 100],
        "Recovery (%)": [annual_rates["recovery"] / pre_rate * 100],
    }, index=["Net IS"])

    # Adjusted expansion/intensification rows represent annual transitions;
    # year_1=start through year_1=end-1 covers each corresponding IS window.
    df = pd.read_csv(IS_DATA)
    columns = list(IS_COLUMNS.values())
    period_means = {
        period: df.loc[df["year_1"].between(start, end - 1), columns].mean()
        for period, (start, end) in IS_WINDOWS.items()
    }
    pre = period_means["pre"]
    change_stats = pd.DataFrame({
        "Reduction (%)": (period_means["post"] - pre) / pre * 100,
        "Recovery (%)": period_means["recovery"] / pre * 100,
    })
    change_stats = change_stats.rename(
        index={column: name for name, column in IS_COLUMNS.items()})
    return pd.concat([net_stats, change_stats])


if __name__ == "__main__":

    ##
    data = load_housing_data()

    means = pd.DataFrame({p: data.loc[a:b].mean() for p, (a, b) in PERIODS.items()})
    pre = means["2006-2008"]
    # Project convention: reduction negative; 100% recovery = back to pre-crisis level.
    means["Reduction (%)"] = (means["2009-2011"] - pre) / pre * 100
    means["Recovery (%)"] = means["2018-2020"] / pre * 100
    housing_stats = means[["Reduction (%)", "Recovery (%)"]]
    comparison = pd.concat([read_is_reduction_recovery(), housing_stats])
    print(comparison.round(2).to_string())

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 16,
        "axes.labelsize": 20,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 14,
    })
    fig, (ax, axp) = plt.subplots(1, 2, figsize=(21, 7),
                                  gridspec_kw={"width_ratios": [1.5, 1]})
    
    series_styles = {
        0: ("#0072B2", "o", 10),
        1: ("#D55E00", "^", 12),
    }
    for i, name in enumerate(data.columns):
        color, marker, market_size = series_styles[i]
        ax.plot(data.index, data[name], marker=marker, markersize=market_size, lw=3.0,
                color=color, label=name)
        
    ax.set(xlim=(1987, 2021), xlabel="Year", ylabel="Housing units (thousands)")
    years = list(range(1988, 2021, 1))
    ax.set_xticks(years)
    ax.set_xticklabels([f"{year % 100:02d}" for year in years])
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=16, frameon=False, loc="lower left")
    # ax.text(-0.06, 1.02, "a", transform=ax.transAxes,
    #         fontsize=24, fontweight="bold", ha="left", va="top")

    comparison.plot.bar(ax=axp, color=["#CC79A7", "#009E73"], rot=0)
    axp.axhline(0, color="black", lw=0.8)
    axp.set(xlabel="", ylabel="Percentage (%)", ylim=(-75, 115))
    axp.set_xticks(range(len(comparison)))
    axp.set_xticklabels(["Net IS", "IS\nexpansion", "IS\nintensification"] +
                        [f"Housing\n{name.lower()}" for name in data.columns])
    axp.legend(frameon=True, fontsize=16, loc="upper left",
               bbox_to_anchor=(0.16, 1.0))
    # axp.text(-0.12, 1.02, "b", transform=axp.transAxes,
    #          fontsize=24, fontweight="bold", ha="left", va="top")
    # axp.legend(fontsize=14, loc="upper center", bbox_to_anchor=(0.5, -0.22),
    #            ncol=2, frameon=False)
    for container in axp.containers:
        axp.bar_label(container, fmt="%.1f", fontsize=16,
                      label_type="edge", padding=6)

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    plt.show()
