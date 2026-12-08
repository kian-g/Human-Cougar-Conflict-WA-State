"""
Kian Giuliano
CSE 163 Final Project: Human-Cougar Conflict in Washington State

This file has the statistics for RQ1 and RQ2.

RQ1 counts the records in each band of distance to the nearest WUI area
and county road, and tests whether WUI records lie closer to roads than
Wildland records (Mann-Whitney U and Welch's t-test on log distance) on
the full data and on robustness subsets. It also compares records with
random points in the same land class, since WUI land itself sits closer
to roads than wildland does.

RQ2 measures the Spearman correlation between road density and records
per grid cell, with p-values from permutation tests. The count in every
cell is one version. A second is whether a cell has any record, and a
third is the count only in cells that already have one. The permutations
can shuffle across the whole state or only within blocks of nearby
cells, which keeps regional differences in reporting effort.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats

# Distance bands in meters. The first band, from -infinity to 0, holds only
# the records at a distance of exactly 0 (for example, inside the WUI).
DISTANCE_EDGES = [-np.inf, 0, 250, 1000, 5000, np.inf]
DISTANCE_LABELS = ['0', '0-0.25 km', '0.25-1 km', '1-5 km', '>5 km']
# Distance to a road line is almost never exactly 0, so the road bands
# start at 0-0.25 km
ROAD_EDGES = [-np.inf, 250, 1000, 5000, np.inf]
ROAD_LABELS = ['0-0.25 km', '0.25-1 km', '1-5 km', '>5 km']

CONFLICT_TYPES = ['Livestock or Pet Injury/Loss',
                  'Human Safety Confrontation']
# Confirmation codes for reports WDFW verified as a cougar: confirmed
# sightings, confirmed depredations (with or without removal), and human
# safety confrontations. CONF2 is left out because it means the damage was
# caused by another species or cause.
CONFIRMED_CODES = ['SIGHT1', 'CONF1', 'CONF3', 'HUMSAF']


def distance_band_counts(point_sets: dict[str, pd.DataFrame], column: str,
                         edges: list[float] = DISTANCE_EDGES,
                         labels: list[str] = DISTANCE_LABELS
                         ) -> pd.DataFrame:
    """
    Takes a dict from a name to a DataFrame of points. Returns a DataFrame
    with one row per band (named by `labels`, with the band edges in
    `edges`; each band includes its upper edge) and one column per name,
    giving the number of points of that set whose `column` falls in the
    band.
    """
    counts = {}
    for name, points in point_sets.items():
        bands = pd.cut(points[column], edges, labels=labels)
        counts[name] = bands.value_counts().reindex(labels)
    return pd.DataFrame(counts)


def to_percent(counts: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a copy of `counts` where each value is its percentage of its
    column's total.
    """
    return counts / counts.sum() * 100


def is_confirmed(incidents: pd.DataFrame) -> pd.Series:
    """
    Returns a boolean Series that is True for each incident whose
    'Confirmation Code' starts with one of CONFIRMED_CODES (the part before
    the colon, as in 'SIGHT1:Confirmed Sighting'). Missing codes are False.
    """
    prefix = incidents['Confirmation Code'].str.split(':').str[0]
    return prefix.isin(CONFIRMED_CODES)


def is_conflict(incidents: pd.DataFrame) -> pd.Series:
    """
    Returns a boolean Series that is True for each incident whose
    'Incident Type' is a conflict (livestock or pet loss, or a human safety
    confrontation) rather than a sighting.
    """
    return incidents['Incident Type'].isin(CONFLICT_TYPES)


def thin_one_per_cell(points: gpd.GeoDataFrame,
                      seed: int) -> gpd.GeoDataFrame:
    """
    Takes points with a 'cell_id' column and returns one randomly chosen
    point from each grid cell. Points with no cell are dropped. The same
    `seed` always picks the same points.
    """
    in_cell = points.dropna(subset=['cell_id'])
    return in_cell.groupby('cell_id').sample(n=1, random_state=seed)


def rank_biserial(u: float, n1: int, n2: int) -> float:
    """
    Returns the rank-biserial correlation for a Mann-Whitney U statistic
    `u` of group 1 (size `n1`) against group 2 (size `n2`), where `u`
    counts the pairs in which the group 1 value is larger (ties count one
    half). The result is P(group 1 smaller) - P(group 1 larger), from -1 to
    1, so a positive value means group 1 tends to be smaller.
    """
    return 1 - 2 * u / (n1 * n2)


def compare_wui_wildland(points: pd.DataFrame,
                         column: str = 'dist_to_road_m') -> dict[str, float]:
    """
    Tests whether `column` is smaller for points whose 'wui_group' is 'WUI'
    than for points whose group is 'Wildland'. Returns a dict with:
    - 'n_wui', 'n_wildland': the size of each group
    - 'median_wui', 'median_wildland': the median of each group
    - 'median_diff': the Wildland median minus the WUI median
    - 'u', 'mw_p': the one-sided Mann-Whitney U statistic (of the WUI
      group) and p-value
    - 'rank_biserial': the effect size from rank_biserial (positive means
      WUI points tend to be smaller)
    - 'welch_t', 'welch_p': the one-sided Welch's t-test statistic and
      p-value on log(1 + value)
    """
    wui = points.loc[points['wui_group'] == 'WUI', column]
    wildland = points.loc[points['wui_group'] == 'Wildland', column]
    mann_whitney = stats.mannwhitneyu(wui, wildland, alternative='less')
    welch = stats.ttest_ind(np.log1p(wui), np.log1p(wildland),
                            equal_var=False, alternative='less')
    return {
        'n_wui': len(wui),
        'n_wildland': len(wildland),
        'median_wui': wui.median(),
        'median_wildland': wildland.median(),
        'median_diff': wildland.median() - wui.median(),
        'u': mann_whitney.statistic,
        'mw_p': mann_whitney.pvalue,
        'rank_biserial': rank_biserial(mann_whitney.statistic, len(wui),
                                       len(wildland)),
        'welch_t': welch.statistic,
        'welch_p': welch.pvalue,
    }


def rq1_subsets(gbif: gpd.GeoDataFrame, incidents: gpd.GeoDataFrame,
                precise_m: float,
                seed: int) -> dict[str, gpd.GeoDataFrame]:
    """
    Returns a dict from a name to each set of points that RQ1 tests: all
    GBIF records, GBIF records located to within `precise_m` meters, one
    GBIF record per grid cell, all WDFW incidents, confirmed WDFW
    incidents, and WDFW conflicts. Both inputs need a 'cell_id' column.
    """
    uncertainty = gbif['coordinateUncertaintyInMeters']
    return {
        'GBIF, all': gbif,
        f'GBIF, within {precise_m / 1000:g} km': gbif[uncertainty
                                                      <= precise_m],
        'GBIF, one per cell': thin_one_per_cell(gbif, seed),
        'WDFW, all': incidents,
        'WDFW, confirmed': incidents[is_confirmed(incidents)],
        'WDFW, conflicts': incidents[is_conflict(incidents)],
    }


def compare_to_baseline(records: pd.Series,
                        baseline: pd.Series) -> dict[str, float]:
    """
    Tests whether `records` are smaller than `baseline`. Returns a dict
    with:
    - 'n_records', 'n_baseline': the size of each group
    - 'median_records', 'median_baseline': the median of each group
    - 'median_diff': the baseline median minus the records median
    - 'u', 'mw_p': the one-sided Mann-Whitney U statistic (of the records)
      and p-value
    - 'rank_biserial': the effect size from rank_biserial (positive means
      the records tend to be smaller)
    """
    mann_whitney = stats.mannwhitneyu(records, baseline, alternative='less')
    return {
        'n_records': len(records),
        'n_baseline': len(baseline),
        'median_records': records.median(),
        'median_baseline': baseline.median(),
        'median_diff': baseline.median() - records.median(),
        'u': mann_whitney.statistic,
        'mw_p': mann_whitney.pvalue,
        'rank_biserial': rank_biserial(mann_whitney.statistic,
                                       len(records), len(baseline)),
    }


def class_baselines(records: pd.DataFrame, background: pd.DataFrame,
                    column: str = 'dist_to_road_m') -> pd.DataFrame:
    """
    For 'WUI' and for 'Wildland', compares `column` on `records` with the
    same column on `background` points in that 'wui_group'. Returns a
    DataFrame with one row per group, from compare_to_baseline. This asks
    whether reports in a land class lie closer to roads than random
    locations in that same class.
    """
    rows = {}
    for group in ['WUI', 'Wildland']:
        group_records = records.loc[records['wui_group'] == group, column]
        group_background = background.loc[
            background['wui_group'] == group, column]
        rows[group] = compare_to_baseline(group_records, group_background)
    return pd.DataFrame(rows).T


def rq1_tests(subsets: dict[str, pd.DataFrame],
              column: str = 'dist_to_road_m') -> pd.DataFrame:
    """
    Runs compare_wui_wildland on each set of points in `subsets` and
    returns the results as a DataFrame with one row per set.
    """
    rows = {}
    for name, points in subsets.items():
        rows[name] = compare_wui_wildland(points, column)
    return pd.DataFrame(rows).T


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """
    Returns Spearman's rank correlation between `x` and `y`. Tied values
    get the average of their ranks.
    """
    return stats.spearmanr(x, y).statistic


def permute_within_blocks(rng: np.random.Generator,
                          blocks: np.ndarray) -> np.ndarray:
    """
    Returns an array of indices that shuffles positions only among
    positions with the same value in `blocks`. Applying it to an array
    (array[indices]) keeps every value in its own block.
    """
    # Sorting by block and then by a random key lists each block's
    # positions in a random order. Sorting by block alone (stably) lists
    # them in their original order. Matching the two lists up shuffles
    # positions within each block.
    original = np.argsort(blocks, kind='stable')
    shuffled = np.lexsort((rng.random(len(blocks)), blocks))
    indices = np.empty(len(blocks), dtype=int)
    indices[original] = shuffled
    return indices


def permutation_null(x: np.ndarray, y: np.ndarray, n_perm: int, seed: int,
                     blocks: np.ndarray | None = None) -> np.ndarray:
    """
    Returns an array of `n_perm` Spearman correlations between `x` and a
    shuffled copy of `y`, which is the distribution of the correlation if
    `x` and `y` were unrelated. If `blocks` is given, `y` is shuffled only
    within each block. The same `seed` always gives the same result.
    """
    rng = np.random.default_rng(seed)
    # Spearman's rho is the Pearson correlation of the ranks. Standardizing
    # the ranks once turns each correlation into a dot product.
    x_ranks = stats.rankdata(x)
    y_ranks = stats.rankdata(y)
    x_std = (x_ranks - x_ranks.mean()) / x_ranks.std()
    y_std = (y_ranks - y_ranks.mean()) / y_ranks.std()

    null = np.empty(n_perm)
    for i in range(n_perm):
        if blocks is None:
            order = rng.permutation(len(y_std))
        else:
            order = permute_within_blocks(rng, blocks)
        null[i] = np.dot(x_std, y_std[order]) / len(x_std)
    return null


def permutation_p_values(observed: float,
                         null: np.ndarray) -> dict[str, float]:
    """
    Returns the permutation p-values of an `observed` statistic against
    its `null` distribution: 'p_less' (the statistic is smaller than
    chance), 'p_greater' (larger), and 'p_two_sided'. Each counts the
    observed value as one of the permutations, so no p-value is 0.
    """
    n = len(null)
    return {
        'p_less': (np.sum(null <= observed) + 1) / (n + 1),
        'p_greater': (np.sum(null >= observed) + 1) / (n + 1),
        'p_two_sided': (np.sum(np.abs(null) >= abs(observed)) + 1) / (n + 1),
    }


def rq2_pieces(cells: pd.DataFrame, count_column: str
               ) -> dict[str, tuple[pd.Series, pd.Series]]:
    """
    Returns three pairs of (road density, outcome) for the same cells.
    'all cells' uses `count_column` in every cell. 'any record' is 1 when
    that count is at least 1 and 0 otherwise. 'count if any' keeps only
    the cells with a count of at least 1. The first mixes the other two:
    a cell can raise it by gaining a first record, or by gaining another
    record when it already has one.
    """
    count = cells[count_column]
    roads = cells['road_density_km2']
    occupied = count >= 1
    return {
        'all cells': (roads, count),
        'any record': (roads, occupied.astype(int)),
        'count if any': (roads[occupied], count[occupied]),
    }


def rq2_test(x: pd.Series, y: pd.Series, n_perm: int, seed: int,
             blocks: pd.Series) -> tuple[dict[str, float],
                                         dict[str, np.ndarray]]:
    """
    Tests the Spearman correlation between `x` and `y` (one value per grid
    cell) against two permutation nulls: shuffling across all cells
    ('global') and shuffling only within `blocks` ('block'). Returns a
    tuple (results, nulls). `results` has the observed 'rho', the number of
    cells 'n', and the p-values of each null (for example
    'global_p_less'). `nulls` maps 'global' and 'block' to their null
    distributions.
    """
    x_values = x.to_numpy()
    y_values = y.to_numpy()
    rho = spearman_rho(x_values, y_values)
    nulls = {
        'global': permutation_null(x_values, y_values, n_perm, seed),
        'block': permutation_null(x_values, y_values, n_perm, seed,
                                  blocks.to_numpy()),
    }
    results = {'rho': rho, 'n': len(x_values)}
    for name, null in nulls.items():
        for key, value in permutation_p_values(rho, null).items():
            results[name + '_' + key] = value
    return results, nulls
