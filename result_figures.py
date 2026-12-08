"""
Kian Giuliano
CSE 163 Final Project: Human-Cougar Conflict in Washington State

This file has one function per results figure in the final report (RQ1 to
RQ3), plus the interactive Plotly map for RQ2. It uses the colors, sizes,
and save_figure helper from figures.py so every figure looks the same.
"""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from figures import (
    BLUE,
    DARK_GREY,
    GREEN,
    GREY,
    LIGHT_TO_DARK_BLUE,
    MID_GREY,
    ORANGE,
    TEXT_W,
    save_figure,
)
from sklearn.metrics import precision_recall_curve

BAND_COLORS = [GREY, BLUE, GREEN, ORANGE]
MODEL_COLORS = {'Random forest': BLUE, 'RBF SVM': ORANGE}


def plot_distance_bands(road_shares: pd.DataFrame,
                        wui_shares: pd.DataFrame, path: str) -> None:
    """
    Takes two tables of percentages from analysis.to_percent (one row per
    distance band, one column per set of points), for the distance to the
    nearest county road and to the nearest WUI area. Plots them as two
    grouped bar charts side by side.
    """
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.6), sharey=True)
    titles = ['Distance to nearest county road',
              'Distance to nearest WUI area']
    for ax, shares, title in zip(axes, [road_shares, wui_shares], titles):
        n_sets = len(shares.columns)
        width = 0.8 / n_sets
        positions = np.arange(len(shares))
        for i, (name, color) in enumerate(zip(shares.columns, BAND_COLORS)):
            offset = (i - (n_sets - 1) / 2) * width
            ax.bar(positions + offset, shares[name], width=width,
                   color=color, label=name)
        ax.set_xticks(positions, shares.index)
        ax.set_xlabel(title, fontsize=7, color=DARK_GREY)
        ax.tick_params(labelsize=6.5)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Share of points (%)', fontsize=7, color=DARK_GREY)
    axes[1].legend(fontsize=6, frameon=False, loc='upper right')
    fig.suptitle('Cougar Records Are Far Closer to Roads and WUI Than '
                 'Random Points', x=0.01, ha='left', fontsize=8.5,
                 fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def plot_permutation_nulls(observed: dict[str, float],
                           nulls: dict[str, dict[str, np.ndarray]],
                           path: str) -> None:
    """
    Takes, for each count column (for example 'GBIF records'), the
    observed Spearman correlation and a dict of null distributions
    ('global' and 'block') from analysis.rq2_test. Plots one panel per
    count column with a histogram of each null and a line at the observed
    value.
    """
    names = list(observed)
    fig, axes = plt.subplots(1, len(names), figsize=(TEXT_W, 2.2))
    for ax, name in zip(np.atleast_1d(axes), names):
        null_colors = zip(['global', 'block'], [GREY, BLUE],
                          ['Shuffled across WA', 'Shuffled within 50 km'])
        for key, color, label in null_colors:
            ax.hist(nulls[name][key], bins=40, color=color, alpha=0.8,
                    label=label)
        ax.axvline(observed[name], color=ORANGE, linewidth=1.2,
                   label=f'Observed $\\rho$ = {observed[name]:.3f}')
        ax.set_title(name, loc='left', fontsize=7.5, fontweight='bold')
        ax.set_xlabel("Spearman's $\\rho$", fontsize=7, color=DARK_GREY)
        ax.tick_params(labelsize=6.5)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize=5.5, frameon=False, loc='upper left')
    np.atleast_1d(axes)[0].set_ylabel('Permutations', fontsize=7,
                                      color=DARK_GREY)
    fig.suptitle('Observed Correlations vs. What Chance Alone Gives',
                 x=0.01, ha='left', fontsize=8.5, fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def plot_pr_curves(y_test: pd.Series, scores: dict[str, np.ndarray],
                   pr_aucs: dict[str, float], path: str) -> None:
    """
    Plots the precision-recall curve of each model in `scores` (a dict
    from a model name to its scores on the test set), labeled with its
    PR-AUC from `pr_aucs`, and a dashed line at the share of positive
    cells, which is what random guessing gives.
    """
    fig, ax = plt.subplots(1, figsize=(0.49 * TEXT_W, 2.4))
    for name, model_scores in scores.items():
        precision, recall, _ = precision_recall_curve(y_test, model_scores)
        ax.plot(recall, precision, color=MODEL_COLORS[name], linewidth=1,
                label=f'{name} (PR-AUC {pr_aucs[name]:.3f})')
    base_rate = y_test.mean()
    ax.axhline(base_rate, color=MID_GREY, linestyle='--', linewidth=0.8,
               label=f'Random guessing ({base_rate:.3f})')
    ax.set_xlabel('Recall', fontsize=7, color=DARK_GREY)
    ax.set_ylabel('Precision', fontsize=7, color=DARK_GREY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.tick_params(labelsize=6.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(fontsize=5.5, frameon=False, loc='upper right')
    fig.suptitle('Precision-Recall on the Test Cells', x=0.01, ha='left',
                 fontsize=8.5, fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def plot_importance(importance: pd.DataFrame, path: str) -> None:
    """
    Takes the table from model.grouped_permutation_importance and plots a
    horizontal bar chart of the mean drop in PR-AUC for each feature
    group, with one standard deviation as error bars.
    """
    fig, ax = plt.subplots(1, figsize=(0.49 * TEXT_W, 2.4))
    labels = importance.index.str.replace(' and ', '\nand ')
    ax.barh(labels, importance['mean_drop'], xerr=importance['sd_drop'],
            color=BLUE, error_kw={'elinewidth': 0.6, 'capsize': 2,
                                  'ecolor': DARK_GREY})
    ax.invert_yaxis()
    ax.axvline(0, color=DARK_GREY, linewidth=0.6)
    ax.set_xlabel('Drop in test PR-AUC when shuffled', fontsize=7,
                  color=DARK_GREY)
    ax.tick_params(labelsize=6.5)
    ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Which Features the Model Relies On', x=0.01, ha='left',
                 fontsize=8.5, fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def plot_risk_map(grid: gpd.GeoDataFrame, probabilities: np.ndarray,
                  gbif: gpd.GeoDataFrame, boundary: gpd.GeoDataFrame,
                  path: str) -> None:
    """
    Plots a map of each grid cell's percentile rank among all cells by its
    out-of-fold predicted probability of having a GBIF record, with the
    GBIF records on top as small dots. Ranks are shown instead of the
    probabilities because balanced class weights push every probability
    up, so only their order is meaningful.
    """
    cells = grid.copy()
    cells['percentile'] = pd.Series(probabilities).rank(pct=True) * 100
    fig, ax = plt.subplots(1, figsize=(TEXT_W, 3.2))
    cells.plot(ax=ax, column='percentile', cmap=LIGHT_TO_DARK_BLUE,
               vmin=0, vmax=100, linewidth=0)
    boundary.plot(ax=ax, color='none', edgecolor=MID_GREY, linewidth=0.4)
    gbif.plot(ax=ax, color="#FFFF00", markersize=1.5, linewidth=0,
              label=f'GBIF record ({len(gbif):,})')
    ax.set_aspect('equal')
    ax.set_axis_off()
    colorbar = fig.colorbar(ax.collections[0], ax=ax, shrink=0.6)
    colorbar.set_label('Percentile of predicted probability', fontsize=7,
                       color=DARK_GREY)
    colorbar.ax.tick_params(labelsize=6.5)
    colorbar.outline.set_visible(False)
    ax.legend(loc='lower left', fontsize=6, markerscale=4, frameon=False)
    fig.suptitle('Where the Random Forest Expects Cougar Records', x=0.01,
                 ha='left', fontsize=8.5, fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def write_grid_map(grid: gpd.GeoDataFrame, gbif: gpd.GeoDataFrame,
                   path: str) -> None:
    """
    Writes an interactive Plotly map to `path` (an .html file) of county
    road density on the grid. Hovering over a cell shows its road density,
    WUI share, and number of GBIF records and WDFW incidents, and the GBIF
    records are drawn on top as dots.
    """
    cells = grid.to_crs('EPSG:4326')
    cells['road_density'] = cells['road_density_km2'].round(2)
    cells['wui_percent'] = (cells['wui_share'] * 100).round(1)
    points = gbif.to_crs('EPSG:4326')

    fig = px.choropleth_map(
        cells, geojson=cells.geometry.__geo_interface__,
        locations=cells.index, color='road_density',
        color_continuous_scale='Blues', range_color=(0, 4),
        hover_data={'county': True, 'road_density': True,
                    'wui_percent': True, 'cougar_count': True,
                    'incident_count': True},
        labels={'road_density': 'Road density (km/km²)',
                'wui_percent': 'WUI (%)', 'cougar_count': 'GBIF records',
                'incident_count': 'WDFW incidents', 'county': 'County'},
        map_style='carto-positron', opacity=0.6, zoom=5.6,
        center={'lat': 47.4, 'lon': -120.5})
    fig.add_scattermap(lat=points.geometry.y, lon=points.geometry.x,
                       mode='markers', name='GBIF records',
                       marker={'size': 5, 'color': ORANGE},
                       hovertext=points['year'].astype(str),
                       hoverinfo='text')
    fig.update_traces(marker_line_width=0, selector={'type': 'choroplethmap'})
    fig.update_layout(title='County road density and cougar records, '
                      '5 km grid', margin={'l': 0, 'r': 0, 't': 40, 'b': 0})
    fig.write_html(path, include_plotlyjs='cdn')
