"""
Kian Giuliano
CSE 163 Final Project: Human-Cougar Conflict in Washington State

This file has one function per figure in the EDA report. Each one takes
the data it plots and the path to save the figure to.

Each figure is drawn at the size it is printed at in eda.tex (a fraction
of TEXT_W, the width of the report's text), so the font sizes set in each
function are the sizes the text prints at.
"""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import StrMethodFormatter
from spatial import WUI_CODES

TEXT_W = 6.27  # width of the report's text in inches

# Colors shared by the figures
BLUE = '#2a78d6'
ORANGE = '#eb6834'
GREEN = '#1baf7a'
GREY = '#c3c2b7'
MID_GREY = '#898781'
DARK_GREY = '#52514e'

# A colormap from light blue to dark blue. matplotlib's 'Blues' starts at
# white, which makes the lowest values disappear into the background.
LIGHT_TO_DARK_BLUE = LinearSegmentedColormap.from_list(
    'light_to_dark_blue',
    ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7',
     '#3987e5', '#2a78d6', '#256abf', '#1c5cab', '#184f95', '#104281',
     '#0d366b'])

INCIDENT_ORDER = ['Sighting', 'Livestock or Pet Injury/Loss',
                  'Human Safety Confrontation']
INCIDENT_COLORS = [BLUE, ORANGE, GREEN]  # in the same order
WUI_GROUP_ORDER = ['WUI', 'Wildland', 'Other']

HEXBIN_DOWNSAMPLE = 10  # use every 10th raster cell (30 m -> 300 m)
HEXBIN_ACROSS = 80  # number of hexagons across the map


def save_figure(fig, path: str) -> None:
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


def plot_incident_map(incidents: gpd.GeoDataFrame, roads: gpd.GeoDataFrame,
                      boundary: gpd.GeoDataFrame, path: str) -> None:
    """
    Plots a map of every WDFW incident colored by its type, on top of the
    county roads and the outline of Washington.
    """
    fig, ax = plt.subplots(1, figsize=(0.56 * TEXT_W, 2.6))
    roads.plot(ax=ax, color=GREY, linewidth=0.1)
    boundary.plot(ax=ax, color='none', edgecolor=MID_GREY, linewidth=0.4)
    for incident_type, color in zip(INCIDENT_ORDER, INCIDENT_COLORS):
        of_type = incidents[incidents['Incident Type'] == incident_type]
        label = f'{incident_type} ({len(of_type):,})'
        of_type.plot(ax=ax, color=color, markersize=1.2, linewidth=0,
                     label=label)
    ax.legend(loc='upper left', bbox_to_anchor=(0, 0), markerscale=4,
              fontsize=5.5, handletextpad=0.1, borderaxespad=0,
              frameon=False, labelcolor=DARK_GREY)
    ax.set_axis_off()
    fig.suptitle('Where Cougar Incidents Were Reported', x=0.01, ha='left',
                 fontsize=8.5, fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def plot_gbif_by_year(gbif: gpd.GeoDataFrame, path: str) -> None:
    """
    Plots a bar chart of the number of GBIF records observed in each year.
    Records with no year are left out.
    """
    year_counts = gbif['year'].value_counts().sort_index()

    fig, ax = plt.subplots(1, figsize=(0.49 * TEXT_W, 1.9))
    ax.bar(year_counts.index, year_counts.values, color=BLUE, width=0.8)
    ax.set_xlabel('Year observed', fontsize=7, color=DARK_GREY)
    ax.set_ylabel('GBIF records', fontsize=7, color=DARK_GREY)
    ax.tick_params(labelsize=6.5)
    ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Most GBIF Records Are From 2015 or Later', x=0.01,
                 ha='left', fontsize=8.5, fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def plot_gbif_basis(gbif: gpd.GeoDataFrame, path: str) -> None:
    """
    Plots a horizontal bar chart of the number of GBIF records of each
    basisOfRecord (how the record was made), with each bar labeled by its
    count and share of all records.
    """
    basis = gbif['basisOfRecord'].value_counts()
    # 'HUMAN_OBSERVATION' -> 'Human Observation'
    labels = basis.index.str.replace('_', ' ').str.title()
    total = basis.sum()

    fig, ax = plt.subplots(1, figsize=(0.49 * TEXT_W, 1.5))
    ax.barh(labels, basis.values, color=BLUE)
    ax.invert_yaxis()  # put the biggest bar on top
    for i in range(len(basis)):
        count = basis.iloc[i]
        share = count / total
        if share < 0.005:
            share_text = '<1%'
        else:
            share_text = f'{share:.0%}'
        ax.text(count + 4, i, f'{count:,} ({share_text})', va='center',
                fontsize=6.5, color=DARK_GREY)
    ax.set_xlim(0, basis.max() * 1.35)  # leave room for the labels
    ax.set_xlabel('GBIF records', fontsize=7, color=DARK_GREY)
    ax.tick_params(labelsize=6.5)
    ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('GBIF Records Are Mostly Human Observations', x=0.01,
                 ha='left', fontsize=8.5, fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def plot_wui_classes(classes: pd.DataFrame, path: str) -> None:
    """
    Plots a horizontal bar chart of the number of raster cells in each WUI
    class on a log scale, with the Intermix and Interface (WUI) classes in
    blue and each bar labeled with its count and share of all cells.
    """
    labels = classes['WUI_DESC_N'].str.replace('Structure Density',
                                               'Density')
    labels = labels.str.replace('Non-Vegetated', 'Non-Veg.')
    is_wui = classes['VALUE'].isin(WUI_CODES)
    colors = []
    for wui in is_wui:
        if wui:
            colors.append(BLUE)
        else:
            colors.append(GREY)
    shares = classes['COUNT'] / classes['COUNT'].sum() * 100

    fig, ax = plt.subplots(1, figsize=(0.46 * TEXT_W, 2.7))
    ax.barh(labels, classes['COUNT'], color=colors)
    ax.invert_yaxis()  # keep the classes in the table's order
    ax.set_xscale('log')
    for i in range(len(classes)):
        count = classes['COUNT'].iloc[i]
        share = shares.iloc[i]
        if share < 0.1:
            share_text = '<0.1%'
        else:
            share_text = f'{share:.1f}%'
        ax.text(count * 1.3, i, f'{count:,} ({share_text})', va='center',
                fontsize=5.5, color=DARK_GREY)

    ax.set_xlim(2e4, classes['COUNT'].max() * 1000)
    ax.set_xticks([1e5, 1e7], ['100k', '10M'])
    ax.minorticks_off()
    ax.spines['bottom'].set_bounds(2e4, classes['COUNT'].max())
    ax.set_xlabel('Pixel count (log scale)', fontsize=7, color=DARK_GREY)
    ax.xaxis.set_label_coords(0.3, -0.11)
    ax.tick_params(axis='x', labelsize=6.5)
    ax.tick_params(axis='y', labelsize=6)
    ax.spines[['top', 'right']].set_visible(False)

    wui_share = classes.loc[is_wui, 'COUNT'].sum() / classes['COUNT'].sum()
    fig.suptitle(f'Intermix and Interface WUI Cover {wui_share:.1%}\n'
                 'of Total Area', x=0.01, ha='left', fontsize=8.5,
                 fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def plot_wui_hexbin(tif: str, path: str) -> None:
    """
    Plots a hexbin map of Washington where each hexagon is colored by the
    percentage of its raster cells that are WUI. Uses every
    HEXBIN_DOWNSAMPLE-th row and column of the raster, which is still about
    2 million cells.
    """
    with rasterio.open(tif) as src:
        cells = src.read(1)
        nodata = src.nodata
        left = src.bounds.left
        top = src.bounds.top
        cell_width, cell_height = src.res
    small = cells[::HEXBIN_DOWNSAMPLE, ::HEXBIN_DOWNSAMPLE]

    # The row and column of every cell that has data, and its x/y location
    rows, cols = np.nonzero(small != nodata)
    xs = left + cols * cell_width * HEXBIN_DOWNSAMPLE
    ys = top - rows * cell_height * HEXBIN_DOWNSAMPLE
    # 100 for a WUI cell and 0 otherwise, so the mean is the WUI percentage
    wui_percent = np.isin(small[rows, cols], WUI_CODES) * 100

    # gridsize takes the number of hexagons across and down. Given only the
    # number across, matplotlib assumes the map is square and stretches the
    # hexagons, so set the number down from the map's real shape. Rows of
    # hexagons are sqrt(3) times closer together than columns.
    width = xs.max() - xs.min()
    height = ys.max() - ys.min()
    n_down = int(HEXBIN_ACROSS * height / width / np.sqrt(3))

    fig, ax = plt.subplots(1, figsize=(0.52 * TEXT_W, 1.9))
    # mincnt leaves out hexagons with fewer than 50 cells, which are mostly
    # small slivers along the border
    hexes = ax.hexbin(xs, ys, C=wui_percent, reduce_C_function=np.mean,
                      gridsize=(HEXBIN_ACROSS, n_down), mincnt=50,
                      cmap=LIGHT_TO_DARK_BLUE, vmin=0, vmax=50, linewidths=0)
    ax.set_aspect('equal')
    ax.set_axis_off()

    colorbar = fig.colorbar(hexes, ax=ax, shrink=0.6, extend='max')
    colorbar.set_label('% of hexagon in WUI', fontsize=7, color=DARK_GREY)
    colorbar.ax.tick_params(labelsize=6.5)
    colorbar.outline.set_visible(False)
    fig.suptitle('WUI Clusters Along I-5 and Around Spokane', x=0.01,
                 ha='left', fontsize=8.5, fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def plot_road_density_map(grid: gpd.GeoDataFrame,
                          boundary: gpd.GeoDataFrame, path: str) -> None:
    """
    Plots a map of county road density (km of road per km^2) on the grid.
    """
    fig, ax = plt.subplots(1, figsize=(0.5 * TEXT_W, 1.9))
    grid.plot(ax=ax, column='road_density_km2', cmap=LIGHT_TO_DARK_BLUE,
              vmin=0, vmax=4, linewidth=0, legend=True,
              legend_kwds={'shrink': 0.6, 'extend': 'max'})
    boundary.plot(ax=ax, color='none', edgecolor=DARK_GREY, linewidth=0.4)
    ax.set_axis_off()

    # geopandas adds the colorbar as a second set of axes in the figure
    colorbar_ax = fig.axes[1]
    colorbar_ax.set_ylabel('County road density\n(km of road / km$^2$)',
                           fontsize=7, color=DARK_GREY)
    colorbar_ax.tick_params(labelsize=6.5)
    fig.suptitle('County Road Density Peaks Around the I-5\n'
                 'Cities and Spokane', x=0.01, ha='left', fontsize=8.5,
                 fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def plot_road_density_hist(grid: gpd.GeoDataFrame, path: str) -> None:
    """
    Plots a histogram of county road density per grid cell, with a dashed
    line at the median. Cells above 3 km per km^2 are counted in the last
    bar.
    """
    density = grid['road_density_km2']
    median = density.median()

    fig, ax = plt.subplots(1, figsize=(0.48 * TEXT_W, 2.1))
    ax.hist(density.clip(upper=3), bins=np.arange(0, 3.25, 0.25),
            color=BLUE, edgecolor='white', linewidth=0.5)
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3],
                  ['0', '0.5', '1', '1.5', '2', '2.5', '3+'])
    ax.axvline(median, color='black', linewidth=0.6, linestyle='--')
    ax.text(median + 0.05, ax.get_ylim()[1] * 0.92, f'median {median:.2f}',
            fontsize=6.5, color=DARK_GREY)
    ax.set_xlabel('County road density (km / km$^2$, 5 km cells)',
                  fontsize=7, color=DARK_GREY)
    ax.set_ylabel('Grid cells', fontsize=7, color=DARK_GREY)
    ax.tick_params(labelsize=6.5)
    ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Road Density Is Right-Skewed, With Many\n'
                 'Roadless Cells', x=0.01, ha='left', fontsize=8.5,
                 fontweight='bold')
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
    ax.set_xlabel('County road density (km per km$^2$), number of 5 km '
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
