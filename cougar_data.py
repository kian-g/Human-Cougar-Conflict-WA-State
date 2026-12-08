"""
Kian Giuliano
CSE 163 Final Project: Human-Cougar Conflict in Washington State

This file loads and cleans the four datasets used in the project (WDFW
dangerous incidents, GBIF cougar occurrences, the WADNR Wildland-Urban
Interface (WUI) raster, and the WSDOT county roads), plus the Census
outlines of Washington and its counties. It also has helper functions that
summarize a DataFrame.
"""

import os

import geopandas as gpd
import pandas as pd
import rasterio
import requests
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

# WA State Plane South. It is the WUI raster's CRS, and its unit is the
# US survey foot.
CRS = 'EPSG:2927'
FT_TO_M = 0.3048006096  # meters in one US survey foot
WUI_CELL_M = 30  # side length of one WUI raster cell in meters
WA_AREA_KM2 = 184827  # total area of Washington (land and water)

WA_PATH = 'data/wa_boundary.geojson'
COUNTIES_PATH = 'data/wa_counties.geojson'
INCIDENTS_PATH = 'data/Dangerous Incidents - Cougar.csv'
GBIF_PATH = 'data/gbif_cougar_wa.csv'
ROADS_PATH = 'data/WSDOT_-_County_Road_(CRAB).geojson'
WUI_TIF = 'data/wui_wa_tif/wui.tif'

STATES_URL = ('https://www2.census.gov/geo/tiger/GENZ2023/shp/'
              'cb_2023_us_state_20m.zip')
COUNTIES_URL = ('https://www2.census.gov/geo/tiger/GENZ2023/shp/'
                'cb_2023_us_county_20m.zip')
WA_STATE_FIPS = '53'
GBIF_MATCH_URL = 'https://api.gbif.org/v1/species/match'
GBIF_SEARCH_URL = 'https://api.gbif.org/v1/occurrence/search'
GBIF_PAGE_SIZE = 300  # the most records the GBIF API returns per request
GBIF_COLUMNS = ['gbifID', 'decimalLongitude', 'decimalLatitude', 'year',
                'month', 'basisOfRecord', 'coordinateUncertaintyInMeters',
                'datasetName', 'institutionCode']


def load_wa_boundary(path: str = WA_PATH) -> gpd.GeoDataFrame:
    """
    Returns a one-row GeoDataFrame with the outline of Washington in CRS.
    If the file at `path` does not exist yet, downloads the US Census state
    outlines and saves just Washington to `path` first.
    """
    if not os.path.exists(path):
        states = gpd.read_file(STATES_URL)
        washington = states[states['STUSPS'] == 'WA']
        washington.to_file(path, driver='GeoJSON')
    return gpd.read_file(path).to_crs(CRS)


def load_wa_counties(path: str = COUNTIES_PATH) -> gpd.GeoDataFrame:
    """
    Returns a GeoDataFrame in CRS with one row per Washington county and
    two columns: the county name ('county') and its outline. If the file
    at `path` does not exist yet, downloads the US Census county outlines
    and saves just Washington's counties to `path` first.
    """
    if not os.path.exists(path):
        counties = gpd.read_file(COUNTIES_URL)
        washington = counties[counties['STATEFP'] == WA_STATE_FIPS]
        washington = washington[['NAME', 'geometry']]
        washington.to_file(path, driver='GeoJSON')
    counties = gpd.read_file(path).to_crs(CRS)
    return counties.rename(columns={'NAME': 'county'})


def load_incidents(path: str = INCIDENTS_PATH) -> gpd.GeoDataFrame:
    """
    Reads the WDFW cougar incident reports and returns them as a
    GeoDataFrame in CRS. The file stores each location as x and y in Web
    Mercator (EPSG:3857). Adds a datetime 'Incident Date', its 'year', and
    the latitude and longitude in degrees ('lat' and 'long').
    """
    df = pd.read_csv(path)
    df['geometry'] = [Point(x, y) for x, y in zip(df['x'], df['y'])]
    incidents = gpd.GeoDataFrame(df, geometry='geometry', crs='EPSG:3857')

    # EPSG:4326 is longitude and latitude in degrees
    degrees = incidents.to_crs('EPSG:4326')
    incidents['lat'] = degrees.geometry.y
    incidents['long'] = degrees.geometry.x

    incidents['Incident Date'] = pd.to_datetime(incidents['Incident Date'],
                                                format='%m/%d/%Y')
    incidents['year'] = incidents['Incident Date'].dt.year
    return incidents.to_crs(CRS)


def fetch_gbif(path: str = GBIF_PATH) -> None:
    """
    Downloads every Puma concolor (cougar) record with coordinates inside
    Washington's bounding box from the GBIF API, and saves the columns in
    GBIF_COLUMNS to `path` as a CSV. The API returns at most GBIF_PAGE_SIZE
    records per request, so this asks for one page at a time until the API
    says there are no more.
    """
    match = requests.get(GBIF_MATCH_URL, params={'name': 'Puma concolor'})
    taxon_key = match.json()['usageKey']

    records = []
    offset = 0
    done = False
    while not done:
        response = requests.get(GBIF_SEARCH_URL, params={
            'taxonKey': taxon_key,
            'decimalLatitude': '45.5,49.1',
            'decimalLongitude': '-124.9,-116.9',
            'hasCoordinate': 'true',
            'hasGeospatialIssue': 'false',
            'occurrenceStatus': 'PRESENT',
            'limit': GBIF_PAGE_SIZE,
            'offset': offset,
        })
        page = response.json()
        records.extend(page['results'])
        done = page['endOfRecords']
        offset += GBIF_PAGE_SIZE

    df = pd.DataFrame(records)
    # reindex keeps these columns in this order, and fills in any column
    # that no record had with missing values
    df = df.reindex(columns=GBIF_COLUMNS)
    df.to_csv(path, index=False)


def load_gbif_raw(path: str = GBIF_PATH) -> pd.DataFrame:
    """
    Returns every GBIF record in Washington's bounding box as a DataFrame.
    Downloads the records with fetch_gbif first if `path` does not exist.
    """
    if not os.path.exists(path):
        fetch_gbif(path)
    return pd.read_csv(path)


def clean_gbif(raw: pd.DataFrame,
               boundary_geom: BaseGeometry) -> gpd.GeoDataFrame:
    """
    Takes the raw GBIF DataFrame and the Washington outline (a shapely
    polygon in CRS). Returns a GeoDataFrame in CRS with only the records
    that are not fossils and that fall inside the outline.
    """
    coordinates = zip(raw['decimalLongitude'], raw['decimalLatitude'])
    points = raw.copy()
    points['geometry'] = [Point(lon, lat) for lon, lat in coordinates]
    points = gpd.GeoDataFrame(points, geometry='geometry', crs='EPSG:4326')
    points = points.to_crs(CRS)

    not_fossil = points['basisOfRecord'] != 'FOSSIL_SPECIMEN'
    in_washington = points.within(boundary_geom)
    return points[not_fossil & in_washington]


def load_roads(path: str = ROADS_PATH) -> gpd.GeoDataFrame:
    """
    Returns the WSDOT county road segments as a GeoDataFrame in CRS, with
    each segment's length in meters in a new 'length_m' column.
    """
    roads = gpd.read_file(path).to_crs(CRS)
    # .length is in the CRS's unit, which is feet
    roads['length_m'] = roads.length * FT_TO_M
    return roads


def load_wui_classes(tif: str = WUI_TIF) -> pd.DataFrame:
    """
    Returns the WUI raster's attribute table, which has one row per WUI
    class, as a DataFrame with three columns: the class code ('VALUE'), the
    class name ('WUI_DESC_N'), and the number of raster cells in the class
    ('COUNT').
    """
    table = gpd.read_file(tif + '.vat.dbf', ignore_geometry=True)
    classes = pd.DataFrame(table[['VALUE', 'WUI_DESC_N', 'COUNT']])
    classes['VALUE'] = classes['VALUE'].astype(int)
    classes['COUNT'] = classes['COUNT'].astype(int)
    return classes


def check_wui_complete(tif: str,
                       classes: pd.DataFrame) -> dict[str, object]:
    """
    Reads every cell of the WUI raster and checks that the number of cells
    with each class code matches the 'COUNT' in `classes`, and that the
    classes plus the NoData cells add up to the whole raster (so no cell
    has any other value). Returns a dict with the raster's shape, the
    number of NoData cells, and the area covered by the classes in km^2.
    """
    with rasterio.open(tif) as src:
        cells = src.read(1)
        nodata = src.nodata

    for value, count in zip(classes['VALUE'], classes['COUNT']):
        assert (cells == value).sum() == count
    n_nodata = (cells == nodata).sum()
    assert classes['COUNT'].sum() + n_nodata == cells.size

    return {
        'shape': cells.shape,
        'n_nodata': int(n_nodata),
        'area_km2': classes['COUNT'].sum() * WUI_CELL_M ** 2 / 1e6,
    }


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame with one row for each column of `df` that has
    missing values, giving the number ('n') and percentage ('pct') of rows
    that are missing. Columns with no missing values are left out.
    """
    missing = df.isna().sum()
    missing = missing[missing > 0]
    return pd.DataFrame({
        'n': missing,
        'pct': (missing / len(df) * 100).round(2),
    })


def seven_number_summary(df: pd.DataFrame,
                         columns: list[str]) -> pd.DataFrame:
    """
    Returns a DataFrame with one row per column in `columns`, giving its
    count and seven-number summary: mean, standard deviation, min, first
    quartile ('q1'), median, third quartile ('q3'), and max.
    """
    summary = df[columns].describe().T
    return summary.rename(columns={'25%': 'q1', '50%': 'median',
                                   '75%': 'q3'})


def print_categorical(df: pd.DataFrame, columns: list[str]) -> None:
    """
    For each column in `columns`, prints every unique value in that column
    of `df` and how many rows have it, including missing values.
    """
    for column in columns:
        print('-- ' + column + ' --')
        print(df[column].value_counts(dropna=False).to_string())
