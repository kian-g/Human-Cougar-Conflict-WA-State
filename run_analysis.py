"""
Kian Giuliano
CSE 163 Final Project: Human-Cougar Conflict in Washington State

This is the main program for the project. It runs the EDA (run_eda.py),
then answers the three research questions:
- RQ1: how GBIF and WDFW records are spread over distance to the nearest
  WUI area and county road, and whether WUI records lie closer to roads
  than Wildland records
- RQ2: whether road density and the number of cougar records per 5 km
  grid cell are correlated
- RQ3: whether a classifier can predict which grid cells have a GBIF
  record from road density and WUI features
It prints every result, saves the result tables to results/ as CSV files,
and saves every figure in the report to figs/.
"""

import os

import analysis
import cougar_data as cd
import geopandas as gpd
import model
import numpy as np
import pandas as pd
import result_figures
import run_eda
import spatial
from run_eda import FIGS_DIR, PRECISE_M, print_header
from shapely.geometry.base import BaseGeometry
from sklearn.base import clone

RESULTS_DIR = 'results/'
SEED = 163  # every random step uses this seed, so results repeat exactly
N_BACKGROUND = 5000  # random points that show what "no preference" means
N_PERMUTATIONS = 9999
BLOCK_M = 50000  # side of the blocks for the within-block permutations
N_BOOTSTRAP = 2000
N_IMPORTANCE_REPEATS = 50
# Counties with no WDFW incident reports at all (see the EDA), where a
# count of 0 means "unknown" rather than "none"
UNCOVERED_COUNTIES = ['Clark', 'Skamania', 'Klickitat', 'San Juan']


def save_table(table: pd.DataFrame, name: str) -> None:
    """
    Prints `table` with each number rounded to 4 significant digits and
    saves it to RESULTS_DIR as `name`.csv.
    """
    print(table.to_string(float_format='{:.4g}'.format))
    table.to_csv(RESULTS_DIR + name + '.csv')


def run_rq1(gbif: gpd.GeoDataFrame, incidents: gpd.GeoDataFrame,
            roads: gpd.GeoDataFrame, wa_geom: BaseGeometry) -> None:
    """
    Prints and saves the RQ1 results: the share of random background
    points, GBIF records, WDFW sightings, and WDFW conflicts in each band
    of distance to the nearest county road and WUI area, and the WUI vs.
    Wildland distance-to-road tests on every robustness subset. Also
    compares records with random points in the same land class, and
    compares random WUI points with random wildland points. Saves the
    distance band figure.
    """
    print_header('RQ1: distance to WUI and roads')
    background = spatial.random_points(wa_geom, N_BACKGROUND, SEED)
    background = run_eda.join_landscape('Random points', background, roads)
    point_sets = {
        'Random points': background,
        'GBIF records': gbif,
        'WDFW sightings': incidents[incidents['Incident Type']
                                    == 'Sighting'],
        'WDFW conflicts': incidents[analysis.is_conflict(incidents)],
    }
    shares = {}
    bands = {
        'dist_to_road_m': (analysis.ROAD_EDGES, analysis.ROAD_LABELS),
        'dist_to_wui_m': (analysis.DISTANCE_EDGES, analysis.DISTANCE_LABELS),
    }
    for column, (edges, labels) in bands.items():
        counts = analysis.distance_band_counts(point_sets, column, edges,
                                               labels)
        print('-- Number of points per band of ' + column + ' --')
        save_table(counts, 'rq1_bands_' + column)
        shares[column] = analysis.to_percent(counts)
        print('-- Percent of points per band of ' + column + ' --')
        save_table(shares[column], 'rq1_band_percent_' + column)

    medians = {}
    for name, points in point_sets.items():
        medians[name] = points[['dist_to_road_m', 'dist_to_wui_m']].median()
    print('-- Median distances (m) --')
    save_table(pd.DataFrame(medians).T, 'rq1_median_distances')

    in_wui = (background['wui_group'] == 'WUI').mean()
    print(f'Random points in the WUI: {in_wui:.1%}')

    subsets = analysis.rq1_subsets(gbif, incidents, PRECISE_M, SEED)
    print('-- WUI vs. Wildland distance to road (one-sided tests) --')
    save_table(analysis.rq1_tests(subsets), 'rq1_tests')

    print('-- Random points: WUI vs. Wildland distance to road --')
    save_table(analysis.rq1_tests({'Random points': background}),
               'rq1_random_geography')
    frames = []
    for name, points in [('GBIF', gbif), ('WDFW', incidents)]:
        table = analysis.class_baselines(points, background)
        table.insert(0, 'dataset', name)
        frames.append(table)
    print('-- Records vs. random points in the same land class --')
    save_table(pd.concat(frames), 'rq1_class_baseline')

    result_figures.plot_distance_bands(
        shares['dist_to_road_m'], shares['dist_to_wui_m'],
        FIGS_DIR + 'rq1_distance_bands.png')


def run_rq2(grid: gpd.GeoDataFrame, gbif: gpd.GeoDataFrame) -> None:
    """
    Prints and saves the RQ2 results: Spearman's rho between road density
    and GBIF records per cell (all cells), and WDFW incidents per cell
    (leaving out the counties WDFW does not cover). Each one is run three
    ways: the count in every cell, whether a cell has any record, and the
    count only in cells that already have one. p-values come from
    permutations across the state and within BLOCK_M blocks. The figure
    uses the count in every cell. Also saves the interactive Plotly map.
    """
    print_header('RQ2: road density vs. records per cell')
    blocks = spatial.block_ids(grid, BLOCK_M)
    print(f'{blocks.nunique()} blocks of {BLOCK_M / 1000:g} km')
    covered = ~grid['county'].isin(UNCOVERED_COUNTIES)
    print(f'Cells in counties WDFW covers: {covered.sum():,} of '
          f'{len(grid):,}')

    tests = {
        'GBIF records': (grid, blocks, 'cougar_count'),
        'WDFW incidents': (grid[covered], blocks[covered],
                           'incident_count'),
    }
    rows = {}
    observed = {}
    nulls = {}
    for name, (cells, cell_blocks, column) in tests.items():
        for piece, (x, y) in analysis.rq2_pieces(cells, column).items():
            results, piece_nulls = analysis.rq2_test(
                x, y, N_PERMUTATIONS, SEED, cell_blocks.loc[y.index])
            rows[name + ', ' + piece] = results
            if piece == 'all cells':
                nulls[name] = piece_nulls
                observed[name] = results['rho']
    save_table(pd.DataFrame(rows).T, 'rq2_spearman')

    result_figures.plot_permutation_nulls(observed, nulls,
                                          FIGS_DIR + 'rq2_permutation.png')
    result_figures.write_grid_map(grid, gbif, FIGS_DIR + 'rq2_grid_map.html')
    print('Saved the interactive map to ' + FIGS_DIR + 'rq2_grid_map.html')


def run_rq3(grid: gpd.GeoDataFrame, gbif: gpd.GeoDataFrame,
            wa: gpd.GeoDataFrame) -> None:
    """
    Prints and saves the RQ3 results: feature summaries for cells with and
    without a GBIF record, the tuned hyperparameters and cross-validated
    PR-AUC of each model, test ROC-AUC and PR-AUC with bootstrap intervals,
    and the grouped permutation importance of the model with the best
    cross-validated PR-AUC. The same chosen models are then refit with
    whole BLOCK_M blocks held out, and those scores are saved beside the
    random-split scores. Saves the precision-recall, importance, and risk
    map figures. The curves and the risk map use the random split.
    """
    print_header('RQ3: predicting cells with a cougar record')
    x, y = model.make_xy(grid)
    print(f'{y.sum()} positive cells of {len(y):,} ({y.mean():.2%})')
    print('-- Feature means by class --')
    save_table(x.groupby(y).mean(), 'rq3_feature_means')

    x_train, x_test, y_train, y_test = model.split(x, y, SEED)
    models = model.tune_models(x_train, y_train, SEED)
    cv_scores = {}
    for name in ['Random forest', 'RBF SVM']:
        search = models[name]
        cv_scores[name] = search.best_score_
        print(f'{name}: best {search.best_params_}, '
              f'CV PR-AUC {search.best_score_:.3f}')

    scores = {}
    table = model.evaluate(models, x_test, y_test)
    for name, fitted in models.items():
        scores[name] = model.positive_scores(fitted, x_test)
        low, high = model.bootstrap_pr_auc(y_test, scores[name],
                                           N_BOOTSTRAP, SEED)
        table.loc[name, 'pr_auc_low'] = low
        table.loc[name, 'pr_auc_high'] = high
    table['cv_pr_auc'] = pd.Series(cv_scores)
    print(f'-- Test set ({y_test.sum()} positive of {len(y_test):,}) --')
    save_table(table, 'rq3_models')

    best = max(cv_scores, key=cv_scores.get)
    print(f'Best model by cross-validated PR-AUC: {best}')
    importance = model.grouped_permutation_importance(
        models[best], x_test, y_test, model.FEATURE_GROUPS,
        N_IMPORTANCE_REPEATS, SEED)
    print('-- Grouped permutation importance (' + best + ', test set) --')
    save_table(importance, 'rq3_importance')

    del scores['Baseline']
    pr_aucs = table['pr_auc'].to_dict()
    result_figures.plot_pr_curves(y_test, scores, pr_aucs,
                                  FIGS_DIR + 'rq3_pr_curves.png')
    result_figures.plot_importance(importance,
                                   FIGS_DIR + 'rq3_importance.png')

    forest = clone(models['Random forest'].best_estimator_)
    probabilities = model.out_of_fold_probabilities(forest, x, y, SEED)
    top_decile = probabilities >= np.quantile(probabilities, 0.9)
    captured = y[top_decile].sum() / y.sum()
    print(f'Out-of-fold: the top 10% of cells by predicted probability '
          f'hold {captured:.1%} of positive cells')
    result_figures.plot_risk_map(grid, probabilities, gbif, wa,
                                 FIGS_DIR + 'rq3_risk_map.png')

    blocks = spatial.block_ids(grid, BLOCK_M).loc[x.index]
    x_block, x_held, y_block, y_held = model.split_by_block(
        x, y, blocks, SEED)
    n_held = blocks.loc[x_held.index].nunique()
    print(f'Held-out blocks: {n_held} of {blocks.nunique()} '
          f'({y_held.sum()} positive cells of {len(y_held):,})')
    refit = {}
    for name, search in models.items():
        if name == 'Baseline':
            refit[name] = clone(search).fit(x_block, y_block)
        else:
            refit[name] = clone(search.best_estimator_).fit(x_block, y_block)
    print('-- Same settings, test cells from held-out blocks --')
    save_table(model.evaluate(refit, x_held, y_held), 'rq3_spatial')


def main() -> None:
    data = run_eda.run_eda()
    wa = data['wa']
    grid = spatial.add_county(data['grid'], cd.load_wa_counties())
    grid = spatial.add_wui_features(grid, cd.WUI_TIF)
    gbif = spatial.add_cell_id(data['gbif'], grid)
    incidents = spatial.add_cell_id(data['incidents'], grid)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    run_rq1(gbif, incidents, data['roads'], wa.geometry.iloc[0])
    run_rq2(grid, gbif)
    run_rq3(grid, gbif, wa)
    print()
    print('Saved result tables to ' + RESULTS_DIR + ' and figures to '
          + FIGS_DIR)


if __name__ == '__main__':
    main()
