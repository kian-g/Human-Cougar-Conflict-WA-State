"""
Kian Giuliano
CSE 163 Final Project: Human-Cougar Conflict in Washington State

This file joins the cougar records (GBIF occurrences and WDFW incidents)
to the landscape layers: the WUI raster, the county roads, and a grid of
square cells covering Washington. It also builds the per-cell WUI
features used by the RQ3 model, draws random background points, and finds
each cell's county and 50 km block. Every GeoDataFrame here is in
EPSG:2927, whose unit is the US survey foot.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from cougar_data import CRS, FT_TO_M
from rasterio import features
from rasterio.transform import Affine
from scipy import ndimage
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

WUI_CODES = [7, 8, 9, 10, 11, 12, 13, 14]  # Intermix (7-10), Interface
WILDLAND_CODES = [1, 99]  # Vegetated Uninhabited, Long-term Non-Buildable
NODATA = 255  # the WUI raster's code for cells with no data
DISTANCE_DOWNSAMPLE = 4  # use every 4th cell (30 m -> 120 m) for distances
WATER = 0  # the WUI raster's code for open water

# Structure density level of each WUI class code: 1 = very low, 2 = low,
# 3 = medium, 4 = high. Codes not listed (uninhabited, water, non-buildable)
# have level 0.
STRUCTURE_LEVELS = {3: 1, 7: 1, 11: 1, 4: 2, 8: 2, 12: 2,
                    5: 3, 9: 3, 13: 3, 6: 4, 10: 4, 14: 4}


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


def make_grid(boundary_geom: BaseGeometry, cell_m: float = 5000,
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


def add_cell_id(points: gpd.GeoDataFrame,
                grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Returns a copy of `points` with a new column 'cell_id' giving the id of
    the grid cell each point falls in. Points outside every cell get a
    missing value, and a point on the edge between two cells gets the
    lower id.
    """
    joined = gpd.sjoin(points, grid[['cell_id', 'geometry']], how='left',
                       predicate='within')
    joined = joined.sort_values('cell_id')
    joined = joined[~joined.index.duplicated(keep='first')]
    return joined.drop(columns='index_right').sort_index()


def random_points(boundary_geom: BaseGeometry, n: int,
                  seed: int) -> gpd.GeoDataFrame:
    """
    Returns a GeoDataFrame in CRS of `n` points drawn uniformly at random
    inside `boundary_geom`. The same `seed` always gives the same points.
    """
    rng = np.random.default_rng(seed)
    xmin, ymin, xmax, ymax = boundary_geom.bounds
    xs = np.array([])
    ys = np.array([])
    # Draw points in the bounding box and keep the ones inside the
    # boundary until there are enough
    while len(xs) < n:
        new_x = rng.uniform(xmin, xmax, 2 * n)
        new_y = rng.uniform(ymin, ymax, 2 * n)
        inside = shapely.contains_xy(boundary_geom, new_x, new_y)
        xs = np.concatenate([xs, new_x[inside]])
        ys = np.concatenate([ys, new_y[inside]])
    points = gpd.points_from_xy(xs[:n], ys[:n])
    return gpd.GeoDataFrame(geometry=points, crs=CRS)


def add_wui_features(grid: gpd.GeoDataFrame, tif: str,
                     factor: int = DISTANCE_DOWNSAMPLE) -> gpd.GeoDataFrame:
    """
    Returns a copy of `grid` with three new columns describing the WUI
    raster inside each cell, counting only land cells (not water or
    NoData):
    - 'land_cells': the number of land cells of the smaller raster
    - 'wui_share': the share of land cells that are WUI
    - 'structure_level': the mean structure density level of the land
      cells (0 = uninhabited up to 4 = high; see STRUCTURE_LEVELS)
    Like add_wui_columns, this uses every `factor`-th row and column of the
    raster. A cell with no land gets 0 for both.
    """
    with rasterio.open(tif) as src:
        cells = src.read(1)
        transform = src.transform
    small = cells[::factor, ::factor]
    small_transform = transform @ Affine.scale(factor)

    # Label every cell of the smaller raster with the id of the grid cell
    # it is in, plus 1, so that 0 means "in no grid cell"
    shapes = zip(grid.geometry, grid['cell_id'] + 1)
    ids = features.rasterize(shapes, out_shape=small.shape,
                             transform=small_transform, fill=0,
                             dtype='int32')

    levels = np.zeros(256)  # the structure level of every possible code
    levels[list(STRUCTURE_LEVELS)] = list(STRUCTURE_LEVELS.values())
    land = (small != WATER) & (small != NODATA) & (ids > 0)
    land_ids = ids[land]
    land_codes = small[land]
    n_ids = grid['cell_id'].max() + 2
    n_land = np.bincount(land_ids, minlength=n_ids)
    n_wui = np.bincount(land_ids, weights=np.isin(land_codes, WUI_CODES),
                        minlength=n_ids)
    level_sum = np.bincount(land_ids, weights=levels[land_codes],
                            minlength=n_ids)

    # np.maximum avoids dividing by 0 for cells with no land
    result = grid.copy()
    row = result['cell_id'] + 1
    result['land_cells'] = n_land[row]
    result['wui_share'] = n_wui[row] / np.maximum(n_land[row], 1)
    result['structure_level'] = level_sum[row] / np.maximum(n_land[row], 1)
    return result


def add_county(grid: gpd.GeoDataFrame,
               counties: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Returns a copy of `grid` with a new column 'county' giving the county
    that each cell's center is in, or the nearest county for a center that
    is in no county (for example, in Puget Sound).
    """
    centers = gpd.GeoDataFrame({'cell_id': grid['cell_id']},
                               geometry=grid.geometry.centroid, crs=CRS)
    joined = gpd.sjoin_nearest(centers, counties[['county', 'geometry']])
    joined = joined.drop_duplicates('cell_id')
    return grid.merge(joined[['cell_id', 'county']], on='cell_id',
                      how='left')


def block_ids(grid: gpd.GeoDataFrame, block_m: float = 50000) -> pd.Series:
    """
    Returns a Series, indexed like `grid`, giving each cell the id of the
    square block `block_m` meters on a side that its center falls in.
    Cells in the same block share an id.
    """
    side = block_m / FT_TO_M  # the CRS is in feet
    centers = grid.geometry.centroid
    blocks = pd.DataFrame({'block_x': (centers.x // side).astype(int),
                           'block_y': (centers.y // side).astype(int)})
    # ngroup numbers each (block_x, block_y) pair 0, 1, 2, ...
    return blocks.groupby(['block_x', 'block_y']).ngroup()
