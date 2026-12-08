"""
Kian Giuliano
CSE 163 Final Project: Human-Cougar Conflict in Washington State

This program tests the functions written for the research questions: the
new helpers in spatial, the RQ1 and RQ2 statistics in analysis, and the
RQ3 model code in model. Most tests run a function on a small example
whose answer I worked out by hand. The last test checks the per-cell WUI
features on the real data against the WUI share of the whole state.
"""

import os
import tempfile

import analysis
import cougar_data as cd
import geopandas as gpd
import model
import numpy as np
import pandas as pd
import rasterio
import spatial
from rasterio.transform import from_origin
from shapely.geometry import box
from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from test_eda import close, make_points

FT_TO_M = cd.FT_TO_M


def test_distance_band_counts() -> None:
    """
    Tests that distances go in the right bands, including values exactly
    on a band edge (each band includes its upper edge), and that
    to_percent makes each column add up to 100.
    """
    points = pd.DataFrame({'d': [0, 100, 250, 251, 999, 1000, 6000]})
    counts = analysis.distance_band_counts({'test': points}, 'd')
    assert list(counts.index) == analysis.DISTANCE_LABELS
    assert list(counts['test']) == [1, 2, 3, 0, 1]

    road = analysis.distance_band_counts({'test': points}, 'd',
                                         analysis.ROAD_EDGES,
                                         analysis.ROAD_LABELS)
    assert list(road['test']) == [3, 3, 0, 1]
    assert close(analysis.to_percent(road)['test'].sum(), 100)
    assert close(analysis.to_percent(road)['test'].iloc[0], 3 / 7 * 100)


def test_is_confirmed_and_is_conflict() -> None:
    """
    Tests that confirmed codes are recognized by the part before the
    colon, that CONF2 (another species) and missing codes are not
    confirmed, and that only livestock and human safety incidents are
    conflicts.
    """
    incidents = pd.DataFrame({
        'Confirmation Code': ['SIGHT1:Confirmed Sighting',
                              'SIGHT2:Unconfirmed Sighting',
                              'CONF2:Conf. Depredation, Other Cause/Species',
                              'HUMSAF:Human Safety Confrontation', None],
        'Incident Type': ['Sighting', 'Sighting',
                          'Livestock or Pet Injury/Loss',
                          'Human Safety Confrontation', None],
    })
    confirmed = analysis.is_confirmed(incidents)
    assert list(confirmed) == [True, False, False, True, False]
    conflict = analysis.is_conflict(incidents)
    assert list(conflict) == [False, False, True, True, False]


def test_thin_one_per_cell() -> None:
    """
    Tests that thinning keeps exactly one point from each cell, drops
    points with no cell, and picks the same points for the same seed.
    """
    points = pd.DataFrame({'cell_id': [0, 0, 0, 1, None],
                           'value': [1, 2, 3, 4, 5]})
    thinned = analysis.thin_one_per_cell(points, seed=1)
    assert len(thinned) == 2
    assert sorted(thinned['cell_id']) == [0, 1]
    assert thinned.loc[thinned['cell_id'] == 1, 'value'].iloc[0] == 4
    again = analysis.thin_one_per_cell(points, seed=1)
    assert list(again['value']) == list(thinned['value'])


def test_rank_biserial() -> None:
    """
    Tests that the rank-biserial correlation is 1 when every group 1 value
    is smaller, -1 when every one is larger, and 0 when U is half of all
    pairs.
    """
    assert analysis.rank_biserial(0, 2, 3) == 1
    assert analysis.rank_biserial(6, 2, 3) == -1
    assert analysis.rank_biserial(3, 2, 3) == 0


def test_compare_wui_wildland() -> None:
    """
    Tests compare_wui_wildland on WUI distances [1, 2, 3] and Wildland
    distances [2, 4, 5, 6]. By hand, the WUI value is larger in one pair
    (3 > 2) and tied in one (2 = 2), so U = 1.5 of 12 pairs and the
    rank-biserial correlation is 1 - 2 * 1.5 / 12 = 0.75. Points in other
    groups are ignored.
    """
    points = pd.DataFrame({
        'wui_group': ['WUI'] * 3 + ['Wildland'] * 4 + ['Other'],
        'dist_to_road_m': [1, 2, 3, 2, 4, 5, 6, 0],
    })
    result = analysis.compare_wui_wildland(points)
    assert result['n_wui'] == 3
    assert result['n_wildland'] == 4
    assert result['median_wui'] == 2
    assert result['median_wildland'] == 4.5
    assert result['median_diff'] == 2.5
    assert close(result['u'], 1.5)
    assert close(result['rank_biserial'], 0.75)
    assert 0 < result['mw_p'] < 0.5  # WUI is smaller, so p is below 1/2
    assert result['welch_t'] < 0


def test_spearman_rho() -> None:
    """
    Tests that Spearman's rho is 1 for any increasing relationship (even a
    curved one), -1 for a decreasing one, and handles ties.
    """
    x = np.array([1, 2, 3, 4, 5])
    assert close(analysis.spearman_rho(x, x ** 3), 1)
    assert close(analysis.spearman_rho(x, -x), -1)
    # Ranks of [1, 1, 2] are [1.5, 1.5, 3]; Pearson with [1, 2, 3] is
    # sqrt(3) / 2
    assert close(analysis.spearman_rho(np.array([1, 2, 3]),
                                       np.array([1, 1, 2])),
                 np.sqrt(3) / 2)


def test_permute_within_blocks() -> None:
    """
    Tests that a within-block permutation uses every position once and
    never moves a value to a different block, and that it changes
    nothing when every position is its own block.
    """
    rng = np.random.default_rng(0)
    blocks = np.array([0, 1, 0, 1, 0, 2, 2])
    indices = analysis.permute_within_blocks(rng, blocks)
    assert sorted(indices) == list(range(len(blocks)))
    assert (blocks[indices] == blocks).all()

    alone = np.arange(5)
    assert list(analysis.permute_within_blocks(rng, alone)) == list(alone)


def test_permutation_null() -> None:
    """
    Tests that for perfectly correlated data every shuffled correlation is
    below the observed 1, and that when x is the same within each block,
    shuffling y within blocks never changes the correlation.
    """
    x = np.arange(50)
    null = analysis.permutation_null(x, x, n_perm=200, seed=0)
    assert len(null) == 200
    assert (null < 1).all()
    assert abs(null.mean()) < 0.1

    block_x = np.repeat([1, 2, 3, 4, 5], 4)
    rng = np.random.default_rng(1)
    y = block_x + rng.random(len(block_x))
    blocks = block_x
    observed = analysis.spearman_rho(block_x, y)
    null = analysis.permutation_null(block_x, y, n_perm=50, seed=0,
                                     blocks=blocks)
    assert np.allclose(null, observed)


def test_permutation_p_values() -> None:
    """
    Tests the p-values for an observed value of 0.5 against the null
    [0.1, 0.6, -0.7, 0.2], counting the observed value as one permutation:
    1 null value is >= 0.5, 3 are <= 0.5, and 2 have |value| >= 0.5.
    """
    p = analysis.permutation_p_values(0.5, np.array([0.1, 0.6, -0.7, 0.2]))
    assert close(p['p_greater'], 2 / 5)
    assert close(p['p_less'], 4 / 5)
    assert close(p['p_two_sided'], 3 / 5)


def test_rq2_test() -> None:
    """
    Tests that rq2_test reports the observed rho, the number of cells, and
    a p-value for each null and direction, and that a perfect positive
    relationship gets the smallest possible one-sided p-value.
    """
    x = pd.Series(np.arange(40.0))
    blocks = pd.Series(np.repeat(np.arange(10), 4))
    results, nulls = analysis.rq2_test(x, x * 2, n_perm=99, seed=0,
                                       blocks=blocks)
    assert close(results['rho'], 1)
    assert results['n'] == 40
    assert close(results['global_p_greater'], 1 / 100)
    assert close(results['block_p_greater'], 1 / 100)
    assert set(nulls) == {'global', 'block'}


def test_add_cell_id() -> None:
    """
    Tests that each point gets the id of the 1 km cell it is in, and a
    point outside the grid gets a missing id.
    """
    side = 1000 / FT_TO_M
    grid = spatial.make_grid(box(0, 0, 2 * side, side), cell_m=1000)
    points = make_points([(side / 2, side / 2), (1.5 * side, side / 2),
                          (5 * side, 5 * side)])
    result = spatial.add_cell_id(points, grid)
    assert list(result['cell_id'][:2]) == [0, 1]
    assert pd.isna(result['cell_id'].iloc[2])
    assert 'cell_id' not in points.columns  # the input is not changed


def test_random_points() -> None:
    """
    Tests that random_points returns the requested number of points, all
    inside the boundary (here an L shape, so many bounding-box points are
    rejected), and the same points for the same seed.
    """
    shape = box(0, 0, 10, 10).difference(box(5, 5, 10, 10))
    points = spatial.random_points(shape, 500, seed=3)
    assert len(points) == 500
    assert points.within(shape).all()
    again = spatial.random_points(shape, 500, seed=3)
    assert points.geom_equals(again).all()


def test_add_wui_features() -> None:
    """
    Tests add_wui_features on an 8x8 raster of 100 ft cells covered by a
    2x2 grid of 400 ft cells (4x4 raster cells each). The left half is
    Intermix Low (code 8: WUI, structure level 2) and the right half is
    Vegetated Uninhabited (code 1: level 0), except one water cell in the
    top-right grid cell and one Interface Medium cell (code 13: WUI, level
    3) in the bottom-right grid cell.
    """
    cells = np.ones((8, 8), dtype=np.uint8)
    cells[:, :4] = 8
    cells[0, 7] = 0
    cells[7, 7] = 13
    transform = from_origin(0, 800, 100, 100)
    grid = spatial.make_grid(box(0, 0, 800, 800), cell_m=400 * FT_TO_M)
    with tempfile.TemporaryDirectory() as folder:
        tif = os.path.join(folder, 'wui.tif')
        with rasterio.open(tif, 'w', driver='GTiff', height=8, width=8,
                           count=1, dtype='uint8', crs=cd.CRS,
                           transform=transform, nodata=255) as dst:
            dst.write(cells, 1)
        result = spatial.add_wui_features(grid, tif, factor=1)

    # make_grid numbers cells bottom-left (0), top-left (1),
    # bottom-right (2), top-right (3)
    by_id = result.set_index('cell_id')
    assert close(by_id.loc[0, 'wui_share'], 1)
    assert close(by_id.loc[1, 'structure_level'], 2)
    assert close(by_id.loc[2, 'wui_share'], 1 / 16)
    assert close(by_id.loc[2, 'structure_level'], 3 / 16)
    assert by_id.loc[3, 'wui_share'] == 0  # 15 land cells, none WUI
    assert by_id.loc[3, 'structure_level'] == 0
    assert 'wui_share' not in grid.columns  # the input is not changed


def test_add_county() -> None:
    """
    Tests that each cell gets the county its center is in, and a cell
    whose center is in no county gets the nearest one.
    """
    side = 1000 / FT_TO_M
    grid = spatial.make_grid(box(0, 0, 3 * side, side), cell_m=1000)
    counties = gpd.GeoDataFrame(
        {'county': ['West', 'East']},
        geometry=[box(0, 0, side, side), box(side, 0, 2 * side, side)],
        crs=cd.CRS)
    result = spatial.add_county(grid, counties)
    assert list(result['county']) == ['West', 'East', 'East']


def test_block_ids() -> None:
    """
    Tests that four 1 km cells share one id in 2 km blocks, and each get
    their own id in 1 km blocks.
    """
    side = 1000 / FT_TO_M
    grid = spatial.make_grid(box(0, 0, 2 * side, 2 * side), cell_m=1000)
    assert spatial.block_ids(grid, block_m=2000).nunique() == 1
    assert spatial.block_ids(grid, block_m=1000).nunique() == 4


def make_separable(n: int) -> tuple[pd.DataFrame, pd.Series]:
    """
    Returns (x, y) with the columns in model.FEATURES and `n` rows, where
    y is 1 exactly when road_density_km2 is above 0.8 (about 20% of rows)
    and the other two columns are random noise.
    """
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.random((n, 3)), columns=model.FEATURES)
    y = (x['road_density_km2'] > 0.8).astype(int)
    return x, y


def test_make_xy() -> None:
    """
    Tests that make_xy keeps the feature columns in order and labels a
    cell 1 when it has at least one GBIF record.
    """
    grid = pd.DataFrame({'road_density_km2': [0, 1, 2],
                         'wui_share': [0, 0.5, 1],
                         'structure_level': [0, 1, 2],
                         'cougar_count': [0, 1, 5], 'other': [9, 9, 9]})
    x, y = model.make_xy(grid)
    assert list(x.columns) == model.FEATURES
    assert list(y) == [0, 1, 1]


def test_split() -> None:
    """
    Tests that the split puts TEST_SIZE of the rows in the test set and
    keeps the share of positives the same in both parts.
    """
    x, y = make_separable(500)
    x_train, x_test, y_train, y_test = model.split(x, y, seed=0)
    assert len(x_test) == 100
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_positive_scores_and_evaluate() -> None:
    """
    Tests that a baseline scores every cell the same (ROC-AUC 0.5, PR-AUC
    equal to the share of positives), that an SVM is scored by its
    decision function, and that a tree that splits on the one useful
    feature is perfect.
    """
    x, y = make_separable(300)
    models = {
        'Baseline': DummyClassifier(strategy='prior').fit(x, y),
        'Tree': DecisionTreeClassifier(max_depth=1).fit(x, y),
        'SVM': SVC().fit(x, y),
    }
    scores = model.positive_scores(models['SVM'], x)
    assert np.allclose(scores, models['SVM'].decision_function(x))
    table = model.evaluate(models, x, y)
    assert close(table.loc['Baseline', 'roc_auc'], 0.5)
    assert close(table.loc['Baseline', 'pr_auc'], y.mean())
    assert close(table.loc['Tree', 'roc_auc'], 1)
    assert close(table.loc['Tree', 'pr_auc'], 1)


def test_bootstrap_pr_auc() -> None:
    """
    Tests that perfect scores give the interval (1, 1), and that giving
    every cell the same score gives exactly the share of positives (0.2),
    since each resample keeps the same number of positives.
    """
    y = pd.Series([0] * 80 + [1] * 20)
    low, high = model.bootstrap_pr_auc(y, np.array(y, dtype=float),
                                       n_boot=100, seed=0)
    assert close(low, 1)
    assert close(high, 1)

    low, high = model.bootstrap_pr_auc(y, np.zeros(100), n_boot=100,
                                       seed=0)
    assert close(low, 0.2)
    assert close(high, 0.2)


def test_grouped_permutation_importance() -> None:
    """
    Tests that for a tree that only uses road density, shuffling the WUI
    group changes nothing (a drop of exactly 0) while shuffling road
    density lowers PR-AUC.
    """
    x, y = make_separable(300)
    tree = DecisionTreeClassifier(max_depth=1).fit(x, y)
    table = model.grouped_permutation_importance(
        tree, x, y, model.FEATURE_GROUPS, n_repeats=5, seed=0)
    assert table.loc['WUI share and structure density', 'mean_drop'] == 0
    assert table.loc['Road density', 'mean_drop'] > 0.5


def test_out_of_fold_probabilities() -> None:
    """
    Tests that out-of-fold probabilities give one value per row between 0
    and 1, and rank the cells perfectly for separable data.
    """
    x, y = make_separable(300)
    probabilities = model.out_of_fold_probabilities(
        DecisionTreeClassifier(max_depth=1), x, y, seed=0)
    assert len(probabilities) == len(x)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert probabilities[y == 1].min() > probabilities[y == 0].max()


def test_class_baselines() -> None:
    """
    WUI records are at 1 m and 3 m, and random WUI points are at 5 m and
    7 m, so every record is closer than every random point. U is 0 of 4
    pairs and the rank-biserial correlation is 1. Wildland records at 10 m
    and 14 m are all farther than random wildland points at 6 m and 8 m,
    so the rank-biserial correlation is -1. Points in other groups are
    ignored.
    """
    records = pd.DataFrame({
        'wui_group': ['WUI', 'WUI', 'Wildland', 'Wildland', 'Other'],
        'dist_to_road_m': [1, 3, 10, 14, 0],
    })
    background = pd.DataFrame({
        'wui_group': ['WUI', 'WUI', 'Wildland', 'Wildland'],
        'dist_to_road_m': [5, 7, 6, 8],
    })
    table = analysis.class_baselines(records, background)
    wui = table.loc['WUI']
    assert wui['n_records'] == 2
    assert wui['median_records'] == 2
    assert wui['median_baseline'] == 6
    assert wui['median_diff'] == 4
    assert wui['u'] == 0
    assert wui['rank_biserial'] == 1
    wildland = table.loc['Wildland']
    assert wildland['median_records'] == 12
    assert wildland['median_baseline'] == 7
    assert wildland['rank_biserial'] == -1


def test_rq2_pieces() -> None:
    """
    Four cells with counts 0, 0, 2, and 5. 'any record' is 0, 0, 1, 1.
    'count if any' keeps only the last two cells, and 'all cells' keeps
    the original counts.
    """
    cells = pd.DataFrame({
        'road_density_km2': [1, 2, 3, 4],
        'cougar_count': [0, 0, 2, 5],
    })
    pieces = analysis.rq2_pieces(cells, 'cougar_count')
    roads, outcome = pieces['any record']
    assert list(roads) == [1, 2, 3, 4]
    assert list(outcome) == [0, 0, 1, 1]
    roads, outcome = pieces['count if any']
    assert list(roads) == [3, 4]
    assert list(outcome) == [2, 5]
    _, outcome = pieces['all cells']
    assert list(outcome) == [0, 0, 2, 5]


def test_split_by_block() -> None:
    """
    Five blocks of two cells each. Holding out blocks keeps every block
    entirely in the training set or entirely in the test set.
    """
    x = pd.DataFrame({
        'road_density_km2': range(10),
        'wui_share': range(10),
        'structure_level': range(10),
    })
    y = pd.Series([0, 1] * 5)
    blocks = pd.Series([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    x_train, x_test, y_train, y_test = model.split_by_block(
        x, y, blocks, seed=0)
    assert len(x_train) + len(x_test) == len(x)
    assert len(y_train) == len(x_train)
    assert len(y_test) == len(x_test)
    train_blocks = set(blocks.iloc[x_train.index])
    test_blocks = set(blocks.iloc[x_test.index])
    assert train_blocks.isdisjoint(test_blocks)
    assert len(train_blocks) >= 1
    assert len(test_blocks) >= 1


def test_real_grid_features() -> None:
    """
    Checks the per-cell WUI features on the real grid: every share is
    between 0 and 1, every structure level between 0 and 4, and the WUI
    share over all cells (weighted by each cell's land raster cells)
    matches the WUI share of non-water area from the raster's class counts
    (13.1%) to within half a percentage point. The two are computed
    separately, so agreement shows the per-cell counts add up.
    """
    wa_geom = cd.load_wa_boundary().geometry.iloc[0]
    grid = spatial.make_grid(wa_geom)
    grid = spatial.add_wui_features(grid, cd.WUI_TIF)
    assert grid['wui_share'].between(0, 1).all()
    assert grid['structure_level'].between(0, 4).all()

    classes = cd.load_wui_classes()
    land = classes[classes['VALUE'] != spatial.WATER]
    is_wui = land['VALUE'].isin(spatial.WUI_CODES)
    expected = land.loc[is_wui, 'COUNT'].sum() / land['COUNT'].sum()
    weighted = (grid['wui_share'] * grid['land_cells']).sum()
    assert abs(weighted / grid['land_cells'].sum() - expected) < 0.005


def main() -> None:
    test_distance_band_counts()
    test_is_confirmed_and_is_conflict()
    test_thin_one_per_cell()
    test_rank_biserial()
    test_compare_wui_wildland()
    test_spearman_rho()
    test_permute_within_blocks()
    test_permutation_null()
    test_permutation_p_values()
    test_rq2_test()
    test_add_cell_id()
    test_random_points()
    test_add_wui_features()
    test_add_county()
    test_block_ids()
    test_make_xy()
    test_split()
    test_positive_scores_and_evaluate()
    test_bootstrap_pr_auc()
    test_grouped_permutation_importance()
    test_out_of_fold_probabilities()
    test_class_baselines()
    test_rq2_pieces()
    test_split_by_block()
    test_real_grid_features()
    print('All tests passed')


if __name__ == '__main__':
    main()
