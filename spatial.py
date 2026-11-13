"""
Kian Giuliano
CSE 163 Final Project: Human-Cougar Conflict in Washington State

This file joins the cougar records (GBIF occurrences and WDFW incidents)
to the landscape layers: the WUI raster, the county roads, and a grid of
square cells covering Washington. Every GeoDataFrame here is in
EPSG:2927, whose unit is the US survey foot.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from cougar_data import CRS, FT_TO_M
from scipy import ndimage
from shapely.geometry import box

WUI_CODES = [7, 8, 9, 10, 11, 12, 13, 14]  # Intermix (7-10), Interface
WILDLAND_CODES = [1, 99]  # Vegetated Uninhabited, Long-term Non-Buildable
NODATA = 255  # the WUI raster's code for cells with no data
DISTANCE_DOWNSAMPLE = 4  # use every 4th cell (30 m -> 120 m) for distances


def wui_group(code: int) -> str:
    """
    Returns the group of a WUI raster class code: 'WUI' for the Intermix
    and Interface classes, 'Wildland' for uninhabited vegetation and land
    that cannot be built on, 'No data' for NODATA, and 'Other' for every
    other code.
    """
    if code in WUI_CODES:
        return 'WUI'
    elif code in WILDLAND_CODES:
        return 'Wildland'
    elif code == NODATA:
        return 'No data'
    else:
        return 'Other'


def distance_to_codes(cells: np.ndarray, cell_size: float,
                      codes: list[int]) -> np.ndarray:
    """
    Takes a 2D array of raster class codes whose square cells are
    `cell_size` wide. Returns an array of the same shape where each value
    is the distance from that cell to the nearest cell whose code is in
    `codes`, in the same unit as `cell_size`. Cells whose code is in
    `codes` have distance 0.
    """
    is_target = np.isin(cells, codes)
    # distance_transform_edt gives each nonzero (True) cell its distance to
    # the nearest zero (False) cell, so pass it the cells that are NOT
    # targets
    return ndimage.distance_transform_edt(~is_target, sampling=cell_size)


def add_wui_columns(points: gpd.GeoDataFrame, tif: str,
                    factor: int = DISTANCE_DOWNSAMPLE
                    ) -> tuple[gpd.GeoDataFrame, int]:
    """
    Returns a tuple (joined, mismatched).

    `joined` is a copy of `points` with three new columns:
    - 'wui_code': the class code of the raster cell each point is in
    - 'wui_group': the group of that code, from wui_group
    - 'dist_to_wui_m': the distance in meters to the nearest WUI cell.
      Computing this on all ~260 million cells is too slow, so it is done
      on a smaller raster that keeps every `factor`-th row and column.

    A WUI point can land on a non-WUI cell of the smaller raster, so it
    would get a distance above 0. Those points are set to 0, and
    `mismatched` is how many there were.
    """
    joined = points.copy()
    with rasterio.open(tif) as src:
        cells = src.read(1)
        left = src.bounds.left
        top = src.bounds.top
        cell_width, cell_height = src.res

    # Row and column of the cell each point is in. Rows count down from
    # the top edge of the raster and columns count right from the left.
    xs = np.array(joined.geometry.x)
    ys = np.array(joined.geometry.y)
    rows = ((top - ys) // cell_height).astype(int)
    cols = ((xs - left) // cell_width).astype(int)
    joined['wui_code'] = cells[rows, cols]
    joined['wui_group'] = joined['wui_code'].apply(wui_group)

    small = cells[::factor, ::factor]
    distance_ft = distance_to_codes(small, cell_width * factor, WUI_CODES)
    # Cell (row, col) of the full raster is in cell
    # (row // factor, col // factor) of the smaller one
    distance_ft = distance_ft[rows // factor, cols // factor]
    joined['dist_to_wui_m'] = distance_ft * FT_TO_M

    in_wui = joined['wui_group'] == 'WUI'
    mismatched = (in_wui & (joined['dist_to_wui_m'] > 0)).sum()
    joined.loc[in_wui, 'dist_to_wui_m'] = 0.0
    return joined, int(mismatched)


def nearest_distance_m(points: gpd.GeoDataFrame,
                       lines: gpd.GeoDataFrame) -> pd.Series:
    """
    Returns a Series with the distance in meters from each point in
    `points` to the nearest line in `lines`, indexed like `points`.
    """
    joined = gpd.sjoin_nearest(points[['geometry']], lines[['geometry']],
                               distance_col='distance_ft')

    distance_ft = joined.groupby(joined.index)['distance_ft'].min()
    return distance_ft * FT_TO_M


def make_grid(boundary_geom, cell_m: float = 5000,
              min_land_frac: float = 0.25) -> gpd.GeoDataFrame:
    """
    Returns a GeoDataFrame of square cells `cell_m` meters on a side that
    cover `boundary_geom` (a shapely polygon in CRS). Each cell gets an id
    ('cell_id') and the area of the cell that is inside the boundary in
    km^2 ('land_km2'). Cells where less than `min_land_frac` of the area is
    inside the boundary are left out.
    """
    side = cell_m / FT_TO_M  # the CRS is in feet
    xmin, ymin, xmax, ymax = boundary_geom.bounds
    boxes = []
    for x in np.arange(xmin, xmax, side):
        for y in np.arange(ymin, ymax, side):
            boxes.append(box(x, y, x + side, y + side))
    grid = gpd.GeoDataFrame(geometry=boxes, crs=CRS)

    grid = grid[grid.intersects(boundary_geom)]
    land_ft2 = grid.intersection(boundary_geom).area
    grid['land_km2'] = land_ft2 * FT_TO_M ** 2 / 1e6
    cell_km2 = (cell_m / 1000) ** 2
    grid = grid[grid['land_km2'] >= min_land_frac * cell_km2]

    grid = grid.reset_index(drop=True)
    grid['cell_id'] = grid.index
    return grid


def add_road_density(grid: gpd.GeoDataFrame,
                     roads: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Returns a copy of `grid` with two new columns: 'road_km', the km of
    road inside each cell, and 'road_density_km2', the km of road per km^2
    of land in the cell. A road that crosses cells is cut at the cell
    edges, so each cell counts only its own piece.
    """
    # overlay cuts each road into one piece per cell it passes through and
    # gives each piece that cell's cell_id
    pieces = gpd.overlay(roads[['geometry']], grid[['cell_id', 'geometry']],
                         how='intersection', keep_geom_type=True)
    pieces['road_km'] = pieces.length * FT_TO_M / 1000
    road_km = pieces.groupby('cell_id')['road_km'].sum()
    road_km = pd.DataFrame({'cell_id': road_km.index,
                            'road_km': road_km.values})

    # A left join keeps the cells with no road in them
    result = grid.merge(road_km, on='cell_id', how='left')
    result['road_km'] = result['road_km'].fillna(0)
    result['road_density_km2'] = result['road_km'] / result['land_km2']
    return result


def add_point_counts(grid: gpd.GeoDataFrame, points: gpd.GeoDataFrame,
                     column: str) -> gpd.GeoDataFrame:
    """
    Returns a copy of `grid` with a new column named `column` giving the
    number of points in `points` that fall inside each cell.
    """
    joined = gpd.sjoin(points[['geometry']], grid[['cell_id', 'geometry']],
                       predicate='within')
    counts = joined.groupby('cell_id').size()
    counts = pd.DataFrame({'cell_id': counts.index, column: counts.values})

    # A left join keeps the cells with no points in them
    result = grid.merge(counts, on='cell_id', how='left')
    result[column] = result[column].fillna(0).astype(int)
    return result
