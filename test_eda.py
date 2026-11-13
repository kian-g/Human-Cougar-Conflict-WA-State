"""
Kian Giuliano
CSE 163 Final Project: Human-Cougar Conflict in Washington State

This program tests the functions in cougar_data, spatial, and validity.
Most tests run a function on a small example whose answer i worked out
by hand. The last test checks the real data in data/.
"""

import math
import os
import tempfile

import cougar_data as cd
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import spatial
import validity
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

FT_TO_M = cd.FT_TO_M


def close(a: float, b: float, tol: float = 1e-6) -> bool:
    """
    Returns True if `a` and `b` are equal to within a relative tolerance of
    `tol`, or within `tol` of each other when both are close to 0. Use this
    instead of == for floats, which are often off by a tiny rounding error.
    """
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def make_points(coordinates: list[tuple[float, float]]) -> gpd.GeoDataFrame:
    """
    Returns a GeoDataFrame in EPSG:2927 with one point for each (x, y)
    pair in `coordinates`, in feet.
    """
    points = [Point(x, y) for x, y in coordinates]
    return gpd.GeoDataFrame(geometry=points, crs=cd.CRS)


def test_wui_group() -> None:
    """
    Tests that each WUI class code goes in the right group, including the
    first and last codes of the WUI range and the NoData value.
    """
    assert spatial.wui_group(7) == 'WUI'
    assert spatial.wui_group(14) == 'WUI'
    assert spatial.wui_group(1) == 'Wildland'
    assert spatial.wui_group(99) == 'Wildland'
    assert spatial.wui_group(0) == 'Other'
    assert spatial.wui_group(6) == 'Other'
    assert spatial.wui_group(15) == 'Other'
    assert spatial.wui_group(255) == 'No data'


def test_distance_to_codes() -> None:
    """
    Tests that on a 3x3 raster of 10-unit cells with one WUI cell in the
    middle, the middle is 0 away, the edge cells are 10 away, and the
    corners are 10 * sqrt(2) away.
    """
    cells = np.array([[1, 1, 1],
                      [1, 8, 1],
                      [1, 1, 1]])
    distance = spatial.distance_to_codes(cells, 10, spatial.WUI_CODES)
    assert distance[1, 1] == 0
    assert close(distance[0, 1], 10)
    assert close(distance[1, 2], 10)
    assert close(distance[0, 0], 10 * math.sqrt(2))

    # With the only WUI cell in one corner, the far corner is
    # 20 * sqrt(2) away
    cells = np.ones((3, 3))
    cells[0, 0] = 12
    distance = spatial.distance_to_codes(cells, 10, spatial.WUI_CODES)
    assert close(distance[2, 2], 20 * math.sqrt(2))


def test_nearest_distance_m() -> None:
    """
    Tests that a point 100 m beside a road is 100 m from it, a point on the
    road is 0 m away, and a point past the end of the road is measured to
    the end of the road.
    """
    one_km = 1000 / FT_TO_M  # in feet, the unit of EPSG:2927
    hundred_m = 100 / FT_TO_M
    road = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (one_km, 0)])],
                            crs=cd.CRS)
    # The third point is 300 m past the end and 400 m to the side
    points = make_points([(one_km / 2, hundred_m),
                          (one_km / 4, 0),
                          (one_km + 3 * hundred_m, 4 * hundred_m)])
    distance = spatial.nearest_distance_m(points, road)
    assert close(distance[0], 100)
    assert close(distance[1], 0)
    assert close(distance[2], 500)  # a 300-400-500 triangle


def test_make_grid() -> None:
    """
    Tests that a 2.1 km x 1 km boundary cut into 1 km cells keeps the two
    full cells (1 km^2 of land each) and drops the 0.1 km^2 sliver, unless
    there is no minimum land share.
    """
    side = 1000 / FT_TO_M
    boundary = box(0, 0, 2.1 * side, side)
    grid = spatial.make_grid(boundary, cell_m=1000, min_land_frac=0.25)
    assert len(grid) == 2
    assert list(grid['cell_id']) == [0, 1]
    assert close(grid['land_km2'][0], 1)
    assert close(grid['land_km2'][1], 1)

    # With no minimum, the sliver is kept with its 0.1 km^2 of land
    grid = spatial.make_grid(boundary, cell_m=1000, min_land_frac=0)
    assert len(grid) == 3
    assert close(grid['land_km2'].min(), 0.1)


def test_add_road_density() -> None:
    """
    Tests that on a 2 x 2 grid of 1 km cells, a 2 km road across the
    bottom two cells puts 1 km of road (density 1.0) in each of them, and
    the top two cells have density 0.
    """
    side = 1000 / FT_TO_M
    grid = spatial.make_grid(box(0, 0, 2 * side, 2 * side), cell_m=1000)
    road = LineString([(0, side / 2), (2 * side, side / 2)])
    roads = gpd.GeoDataFrame(geometry=[road], crs=cd.CRS)
    result = spatial.add_road_density(grid, roads)

    bottom = result[result.geometry.centroid.y < side]
    top = result[result.geometry.centroid.y > side]
    assert len(bottom) == 2
    assert close(bottom['road_density_km2'].iloc[0], 1)
    assert close(bottom['road_density_km2'].iloc[1], 1)
    assert (top['road_density_km2'] == 0).all()
    assert close(result['road_km'].sum(), 2)
    assert 'road_km' not in grid.columns  # the input is not changed


def test_add_point_counts() -> None:
    """
    Tests that points are counted in the 1 km cell they fall in: two
    points in one cell, one in another, and none in the other two.
    """
    side = 1000 / FT_TO_M
    grid = spatial.make_grid(box(0, 0, 2 * side, 2 * side), cell_m=1000)
    points = make_points([(side / 2, side / 2), (side / 3, side / 3),
                          (1.5 * side, 1.5 * side)])
    result = spatial.add_point_counts(grid, points, 'n')
    assert result['n'].sum() == 3
    assert sorted(result['n']) == [0, 0, 1, 2]
    assert 'n' not in grid.columns  # the input is not changed


def test_add_wui_columns() -> None:
    """
    Tests add_wui_columns on an 8x8 test raster of 100 ft cells whose left
    4 columns are WUI (class 8) and right 4 columns are wildland (class 1),
    with a NoData cell in the top-right corner. A point in the WUI half is
    WUI at distance 0, a point just inside the wildland half is Wildland
    and one cell (200 ft) from the WUI on the 2x smaller raster, and a
    point on the NoData cell is 'No data'.
    """
    cells = np.ones((8, 8), dtype=np.uint8)
    cells[:, :4] = 8
    cells[0, 7] = 255
    # The raster's top-left corner is at (0, 800) and its cells are 100 ft
    transform = from_origin(0, 800, 100, 100)
    with tempfile.TemporaryDirectory() as folder:
        tif = os.path.join(folder, 'wui.tif')
        with rasterio.open(tif, 'w', driver='GTiff', height=8, width=8,
                           count=1, dtype='uint8', crs=cd.CRS,
                           transform=transform, nodata=255) as dst:
            dst.write(cells, 1)
        points = make_points([(150, 450), (450, 450), (750, 750)])
        joined, mismatched = spatial.add_wui_columns(points, tif, factor=2)

    assert list(joined['wui_code']) == [8, 1, 255]
    assert list(joined['wui_group']) == ['WUI', 'Wildland', 'No data']
    assert joined.loc[0, 'dist_to_wui_m'] == 0
    # x = 450 ft is in column 2 of the smaller raster, and the nearest WUI
    # cell is in column 1
    assert close(joined.loc[1, 'dist_to_wui_m'], 200 * FT_TO_M)
    assert mismatched == 0
    assert 'wui_group' not in points.columns  # the input is not changed


def test_clean_gbif() -> None:
    """
    Tests that clean_gbif keeps a record inside the boundary, and drops a
    record outside it and a fossil inside it.
    """
    degrees_box = box(-121, 47, -120, 48)
    boundary = gpd.GeoSeries([degrees_box], crs='EPSG:4326').to_crs(cd.CRS)
    raw = pd.DataFrame({
        'decimalLongitude': [-120.5, -110.0, -120.5],
        'decimalLatitude': [47.5, 47.5, 47.6],
        'basisOfRecord': ['HUMAN_OBSERVATION', 'HUMAN_OBSERVATION',
                          'FOSSIL_SPECIMEN'],
    })
    clean = cd.clean_gbif(raw, boundary.iloc[0])
    assert list(clean.index) == [0]
    assert clean.crs == cd.CRS


def test_missing_and_seven_number_summary() -> None:
    """
    Tests that missing_summary lists only the columns with missing values,
    with the right counts and percentages, and that seven_number_summary
    matches values worked out by hand.
    """
    df = pd.DataFrame({'a': [1, 2, 3, 4, None], 'b': [1, 1, 1, 1, 1],
                       'c': [None, None, 'x', 'y', 'z']})
    missing = cd.missing_summary(df)
    assert list(missing.index) == ['a', 'c']
    assert missing.loc['a', 'n'] == 1
    assert missing.loc['a', 'pct'] == 20
    assert missing.loc['c', 'n'] == 2
    assert missing.loc['c', 'pct'] == 40

    summary = cd.seven_number_summary(df, ['a']).loc['a']
    assert summary['count'] == 4
    assert close(summary['mean'], 2.5)
    assert close(summary['median'], 2.5)
    assert summary['min'] == 1
    assert summary['max'] == 4
    assert close(summary['q1'], 1.75)
    assert close(summary['q3'], 3.25)


def test_presence_by_density() -> None:
    """
    Tests that cells go in the right road density bins, and that the share
    and mean count in each bin match a count by hand.
    """
    grid = pd.DataFrame({
        'road_density_km2': [0, 0, 0.2, 0.4, 3.5],
        'cougar_count': [0, 2, 1, 0, 0],
    })
    table = validity.presence_by_density(grid)
    assert table.loc['0 (no road)', 'cells'] == 2
    assert close(table.loc['0 (no road)', 'share'], 0.5)
    assert close(table.loc['0 (no road)', 'mean_count'], 1)
    assert table.loc['0-0.5', 'cells'] == 2
    assert close(table.loc['0-0.5', 'share'], 0.5)
    assert table.loc['3+', 'cells'] == 1
    assert table.loc['1-1.5', 'cells'] == 0
    row = table.loc['0 (no road)']
    assert row['ci_low'] < row['share'] < row['ci_high']


def test_wilson_interval() -> None:
    """
    Tests that the 95% Wilson interval for 5 of 10 is (0.2366, 0.7634),
    and for 0 of 10 it starts at exactly 0.
    """
    low, high = validity.wilson_interval(5, 10)
    assert close(low, 0.2366, tol=1e-4)
    assert close(high, 0.7634, tol=1e-4)
    low, high = validity.wilson_interval(0, 10)
    assert close(low, 0)
    assert close(high, 0.2775, tol=1e-3)


def test_distance_assumptions() -> None:
    """
    Tests that distance_assumptions reports each group's size and median,
    that a symmetric sample has zero skew, and that Levene's p-value is a
    probability.
    """
    points = pd.DataFrame({
        'wui_group': ['WUI'] * 5 + ['Wildland'] * 4 + ['Other'],
        'dist_to_road_m': [1, 2, 3, 4, 5, 10, 20, 30, 1000, 7],
    })
    table = validity.distance_assumptions(points)
    assert list(table.index) == ['WUI', 'Wildland']
    assert table.loc['WUI', 'n'] == 5
    assert table.loc['WUI', 'median'] == 3
    assert close(table.loc['WUI', 'skew'], 0)
    assert table.loc['Wildland', 'skew'] > 1  # 1 long tail
    assert 0 <= validity.levene_p(points) <= 1


def test_real_data() -> None:
    """
    Checks the real data: every kept GBIF record is inside Washington and
    is not a fossil, every WDFW incident is within 2 km of the state (the
    simplified outline cuts off a few coastal points), Incident Type has
    exactly the three expected values plus 25 missing, and the WUI classes
    cover the area of the state.
    """
    wa_geom = cd.load_wa_boundary().geometry.iloc[0]
    gbif = cd.clean_gbif(cd.load_gbif_raw(), wa_geom)
    assert len(gbif) > 0
    assert gbif.within(wa_geom).all()
    assert (gbif['basisOfRecord'] != 'FOSSIL_SPECIMEN').all()

    incidents = cd.load_incidents()
    assert (incidents.distance(wa_geom) * FT_TO_M < 2000).all()
    assert incidents['lat'].between(45.5, 49.1).all()
    types = incidents['Incident Type']
    assert set(types.dropna()) == {'Sighting',
                                   'Livestock or Pet Injury/Loss',
                                   'Human Safety Confrontation'}
    assert types.isna().sum() == 25

    classes = cd.load_wui_classes()
    check = cd.check_wui_complete(cd.WUI_TIF, classes)
    assert abs(check['area_km2'] / cd.WA_AREA_KM2 - 1) < 0.01


def main() -> None:
    test_wui_group()
    test_distance_to_codes()
    test_nearest_distance_m()
    test_make_grid()
    test_add_road_density()
    test_add_point_counts()
    test_add_wui_columns()
    test_clean_gbif()
    test_missing_and_seven_number_summary()
    test_presence_by_density()
    test_wilson_interval()
    test_distance_assumptions()
    test_real_data()
    print('All tests passed')


if __name__ == '__main__':
    main()
