"""
Kian Giuliano
CSE 163 Final Project: Human-Cougar Conflict in Washington State

This file has one function per EDA figure used in the final report. Each
one takes the data it plots and the path to save the figure to.

Each figure is drawn at the size it is printed at (a fraction of TEXT_W,
the width of the report's text), so the font sizes set in each function
are the sizes the text prints at.
"""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import StrMethodFormatter

TEXT_W = 6.27  # width of the report's text in inches

# Colors shared by the figures
BLUE = '#2a78d6'
ORANGE = '#eb6834'
GREEN = '#1baf7a'
GREY = '#c3c2b7'
MID_GREY = '#898781'
DARK_GREY = '#52514e'

LIGHT_TO_DARK_BLUE = LinearSegmentedColormap.from_list(
    'light_to_dark_blue',
    ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7',
     '#3987e5', '#2a78d6', '#256abf', '#1c5cab', '#184f95', '#104281',
     '#0d366b'])

INCIDENT_ORDER = ['Sighting', 'Livestock or Pet Injury/Loss',
                  'Human Safety Confrontation']
INCIDENT_COLORS = [BLUE, ORANGE, GREEN]  # in the same order
WUI_GROUP_ORDER = ['WUI', 'Wildland', 'Other']


def save_figure(fig: plt.Figure, path: str) -> None:
    """
    Saves `fig` to `path` and closes it so it does not use up memory.
    """
    fig.savefig(path, bbox_inches='tight', dpi=300)
    plt.close(fig)


def plot_incidents_per_type(incidents: gpd.GeoDataFrame, path: str) -> None:
    """
    Plots a bar chart of the number of WDFW incidents of each type, with
    the count written above each bar.
    """
    counts = incidents['Incident Type'].value_counts()
    counts = counts[INCIDENT_ORDER]
    labels = ['Sighting', 'Livestock\nor Pet\nInjury/Loss',
              'Human\nSafety\nConfrontation']

    fig, ax = plt.subplots(1, figsize=(0.42 * TEXT_W, 2.2))
    ax.bar(labels, counts, color=INCIDENT_COLORS)
    for i in range(len(counts)):
        ax.text(i, counts.iloc[i] + 40, f'{counts.iloc[i]:,}', ha='center',
                va='bottom', fontsize=6.5, color=DARK_GREY)
    ax.margins(y=0.12)  # leave room for the labels
    ax.set_ylabel('Number of incidents', fontsize=7, color=DARK_GREY)
    ax.tick_params(axis='x', labelsize=6)
    ax.tick_params(axis='y', labelsize=6.5)
    ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Cougar Incidents per Type', x=0.01, ha='left',
                 fontsize=8.5, fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def plot_incidents_by_county(incidents: gpd.GeoDataFrame, path: str) -> None:
    """
    Plots a heatmap of the number of WDFW incidents of each type (rows) in
    each county (columns), with counties ordered from most to fewest
    incidents.
    """
    counts = pd.crosstab(incidents['Incident Type'], incidents['County'])
    counts = counts.loc[INCIDENT_ORDER]
    county_order = counts.sum().sort_values(ascending=False).index
    counts = counts[county_order]

    fig, ax = plt.subplots(1, figsize=(TEXT_W, 1.8))
    sns.heatmap(counts, annot=True, fmt='d', cmap=LIGHT_TO_DARK_BLUE,
                cbar=False, linewidths=0.3, linecolor='white',
                annot_kws={'fontsize': 5}, ax=ax)
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.tick_params(length=0)
    # Put a label on every row and column (seaborn skips some when the
    # figure is small). Each cell's center is at its index + 0.5.
    ax.set_yticks([0.5, 1.5, 2.5],
                  ['Sighting', 'Livestock or Pet\nInjury/Loss',
                   'Human Safety\nConfrontation'],
                  rotation=0, fontsize=6)
    ax.set_xticks(np.arange(len(county_order)) + 0.5, county_order,
                  rotation=60, ha='right', rotation_mode='anchor',
                  fontsize=6)
    fig.suptitle('Cougar Incidents by County', x=0.01, ha='left',
                 fontsize=8.5, fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def plot_road_density_map(grid: gpd.GeoDataFrame, path: str) -> None:
    """
    Plots a map of county road density (km of road per km^2) on the grid,
    styled like the other Washington maps.
    """
    fig, ax = plt.subplots(1, figsize=(0.5 * TEXT_W, 1.9))
    grid.plot(ax=ax, column='road_density_km2', cmap=LIGHT_TO_DARK_BLUE,
              vmin=0, vmax=4, linewidth=0)
    ax.set_aspect('equal')
    ax.set_axis_off()

    # The grid cells are the first (and only) collection drawn on the axes
    cells = ax.collections[0]
    colorbar = fig.colorbar(cells, ax=ax, shrink=0.6, extend='max')
    colorbar.set_label('Road density (km / km$^2$)', fontsize=7,
                       color=DARK_GREY)
    colorbar.ax.tick_params(labelsize=6.5)
    colorbar.outline.set_visible(False)
    fig.suptitle('Road Density Peaks Around I-5 and Spokane', x=0.01,
                 ha='left', fontsize=8.5, fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def plot_dist_to_road_by_wui(gbif: gpd.GeoDataFrame,
                             incidents: gpd.GeoDataFrame, path: str) -> None:
    """
    Plots side-by-side box plots of the distance to the nearest county road
    in each WUI group, for the GBIF records (left) and WDFW incidents
    (right), on a log scale. Distances under 1 m are drawn at 1 m, since a
    log scale cannot show 0.
    """
    fig, [ax1, ax2] = plt.subplots(1, 2, figsize=(TEXT_W, 2.5), sharey=True)
    for ax, points, name in zip([ax1, ax2], [gbif, incidents],
                                ['GBIF occurrences', 'WDFW incidents']):
        data = points[points['wui_group'].isin(WUI_GROUP_ORDER)].copy()
        data['plot_dist'] = data['dist_to_road_m'].clip(lower=1)
        sns.boxplot(data=data, x='wui_group', y='plot_dist',
                    order=WUI_GROUP_ORDER, color=BLUE, saturation=1,
                    fliersize=1, width=0.5, linewidth=0.6,
                    linecolor=DARK_GREY,
                    flierprops={'markeredgecolor': MID_GREY}, ax=ax)

        # Label each box with its number of points
        tick_labels = []
        for group in WUI_GROUP_ORDER:
            n = len(data[data['wui_group'] == group])
            tick_labels.append(f'{group}\n(n={n:,})')
        ax.set_xticks([0, 1, 2], tick_labels)

        ax.set_yscale('log')
        ax.set_ylim(0.5, 5e4)
        # Write the log-scale ticks as 1, 10, 100, ... instead of 10^0, ...
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.set_xlabel('WUI class at point', fontsize=7, color=DARK_GREY)
        ax.tick_params(labelsize=6.5)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_title(name, loc='left', fontsize=7.5, fontweight='bold')
    ax1.set_ylabel('Distance to nearest county road\n'
                   '(m, log scale; under 1 m drawn at 1 m)', fontsize=7,
                   color=DARK_GREY)
    fig.suptitle('Records in the WUI Sit Closer to County Roads Than '
                 'Wildland Records', x=0.01, ha='left', fontsize=8.5,
                 fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def plot_presence_by_density(table: pd.DataFrame, path: str) -> None:
    """
    Takes the table from validity.presence_by_density. Plots a bar chart of
    the percentage of grid cells with at least one GBIF record in each road
    density bin, with 95% Wilson intervals as error bars and a dashed line
    at the percentage across all cells.
    """
    share = table['share'] * 100
    low = table['ci_low'] * 100
    high = table['ci_high'] * 100
    overall = (share * table['cells']).sum() / table['cells'].sum()
    positions = np.arange(len(table))

    fig, ax = plt.subplots(1, figsize=(0.75 * TEXT_W, 2.4))
    ax.bar(positions, share, color=BLUE, width=0.7)
    ax.errorbar(positions, share, yerr=[share - low, high - share],
                fmt='none', ecolor=DARK_GREY, elinewidth=0.6, capsize=2,
                capthick=0.6, label='95% Wilson interval')
    ax.axhline(overall, color=DARK_GREY, linewidth=0.6, linestyle='--',
               label=f'All cells ({overall:.1f}%)')
    for i in range(len(table)):
        ax.text(i, high.iloc[i] + 0.4, f'{share.iloc[i]:.1f}%',
                ha='center', va='bottom', fontsize=6, color=DARK_GREY)

    tick_labels = []
    for label, n in zip(table.index, table['cells']):
        tick_labels.append(f'{label}\n(n={n:,})')
    ax.set_xticks(positions, tick_labels)
    ax.set_xlabel('County road density (km per km$^2$), with n=number of 5 km '
                  'cells in parentheses', fontsize=7, color=DARK_GREY)
    ax.set_ylabel('Cells with $\\geq$1 GBIF record (%)', fontsize=7,
                  color=DARK_GREY)
    ax.tick_params(labelsize=6.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper left', fontsize=6.5, frameon=False)
    fig.suptitle('GBIF Records Do Not Decline With Road Density', x=0.01,
                 ha='left', fontsize=8.5, fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)
