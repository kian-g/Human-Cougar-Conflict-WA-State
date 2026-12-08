"""
Kian Giuliano
CSE 163 Final Project: Human-Cougar Conflict in Washington State

This file checks the assumptions behind the statistical tests planned for
RQ1 (Mann-Whitney U and Welch's t-test on the distance to the nearest
road, WUI vs. Wildland) and RQ2 (Spearman correlation between road
density and the number of cougar records per grid cell).
"""

import numpy as np
import pandas as pd
from scipy import stats

# Road density bins (km of road per km^2). The first bin, from -infinity
# to 0, holds only the cells with no road at all.
DENSITY_EDGES = [-np.inf, 0, 0.5, 1, 1.5, 2, 3, np.inf]
DENSITY_LABELS = ['0 (no road)', '0-0.5', '0.5-1', '1-1.5', '1.5-2', '2-3',
                  '3+']
GROUPS = ['WUI', 'Wildland']


def distance_assumptions(points: pd.DataFrame,
                         column: str = 'dist_to_road_m') -> pd.DataFrame:
    """
    Returns a DataFrame with one row for each group in GROUPS, describing
    the values of `column` for the points in that group: the number of
    points, the median, mean, standard deviation, skew, and Shapiro-Wilk
    normality test p-value, and the skew and Shapiro-Wilk p-value again
    after taking log(1 + value).
    """
    rows = []
    for group in GROUPS:
        values = points.loc[points['wui_group'] == group, column]
        logged = np.log(1 + values)
        rows.append({
            'group': group,
            'n': len(values),
            'median': values.median(),
            'mean': values.mean(),
            'sd': values.std(),
            'skew': stats.skew(values),
            'shapiro_p': stats.shapiro(values).pvalue,
            'log_skew': stats.skew(logged),
            'log_shapiro_p': stats.shapiro(logged).pvalue,
        })
    return pd.DataFrame(rows).set_index('group')


def levene_p(points: pd.DataFrame, column: str = 'dist_to_road_m') -> float:
    """
    Returns the p-value of Levene's test of whether `column` has the same
    variance in the WUI and Wildland groups.
    """
    wui = points.loc[points['wui_group'] == 'WUI', column]
    wildland = points.loc[points['wui_group'] == 'Wildland', column]
    return stats.levene(wui, wildland).pvalue


def wilson_interval(k: float | pd.Series, n: float | pd.Series,
                    z: float = 1.96) -> tuple[float | pd.Series,
                                              float | pd.Series]:
    """
    Returns the Wilson score interval (low, high) for a proportion with `k`
    successes out of `n` trials. `z` sets the confidence level: 1.96 gives
    a 95% interval. `k` and `n` can be numbers or pandas Series (one
    interval per row). In a Series, a row with n = 0 gives a missing
    interval.
    """
    denominator = n + z ** 2
    center = (k + z ** 2 / 2) / denominator
    half_width = z / denominator * (k * (n - k) / n + z ** 2 / 4) ** 0.5
    return center - half_width, center + half_width


def presence_by_density(grid: pd.DataFrame) -> pd.DataFrame:
    """
    Puts the grid cells into the road density bins in DENSITY_EDGES and
    returns a DataFrame with one row per bin, giving the number of cells
    ('cells'), the share of cells with at least one GBIF record ('share')
    with its 95% Wilson interval ('ci_low', 'ci_high'), and the mean number
    of records per cell ('mean_count').
    """
    cells = grid[['road_density_km2', 'cougar_count']].copy()
    cells['density_bin'] = pd.cut(cells['road_density_km2'], DENSITY_EDGES,
                                  labels=DENSITY_LABELS)
    cells['has_record'] = cells['cougar_count'] > 0

    # observed=False keeps the bins that have no cells
    by_bin = cells.groupby('density_bin', observed=False)
    n_cells = by_bin.size()
    n_with_record = by_bin['has_record'].sum()
    low, high = wilson_interval(n_with_record, n_cells)
    return pd.DataFrame({
        'cells': n_cells,
        'share': by_bin['has_record'].mean(),
        'ci_low': low,
        'ci_high': high,
        'mean_count': by_bin['cougar_count'].mean(),
    })
