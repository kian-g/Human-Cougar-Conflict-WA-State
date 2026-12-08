"""
Kian Giuliano
CSE 163 Final Project: Human-Cougar Conflict in Washington State

This program runs the exploratory data analysis. It loads the four
datasets and prints the size, missing values, and summaries of each one.
Then it joins the cougar records to the WUI raster, the county roads, and
a 5 km grid, prints the assumption checks for the statistical tests, and
saves the EDA figures used in the final report to figs/. run_analysis.py
runs this first and then answers the research questions.
"""

import os

import cougar_data as cd
import figures
import geopandas as gpd
import pandas as pd
import spatial
import validity

FIGS_DIR = 'figs/'
PRECISE_M = 1000  # GBIF records located to within 1 km


def print_header(title: str) -> None:
    """
    Prints `title` between two lines of '=' as a section header.
    """
    print()
    print('=' * 70)
    print(title)
    print('=' * 70)


def summarize_incidents(incidents: gpd.GeoDataFrame) -> None:
    """
    Prints the size, missing values, duplicated rows, and variable
    summaries of the WDFW incident data.
    """
    print_header('WDFW dangerous incidents')
    # The columns from the original file, without the ones load_incidents
    # added
    added = ['geometry', 'lat', 'long', 'year']
    source_columns = [c for c in incidents.columns if c not in added]
    source = incidents[source_columns]
    print(f'{len(incidents):,} rows x {len(source_columns)} columns')
    print(cd.missing_summary(source).to_string())
    print('Fully duplicated rows:', source.duplicated().sum())
    summary = cd.seven_number_summary(incidents, ['year', 'lat', 'long'])
    print(summary.round(3).to_string())
    cd.print_categorical(incidents, ['Incident Type', 'Confirmation Code',
                                     'WDFW Region', 'County'])
    print('Date range:', incidents['Incident Date'].min().date(), 'to',
          incidents['Incident Date'].max().date())


def summarize_gbif(raw: pd.DataFrame, gbif: gpd.GeoDataFrame) -> None:
    """
    Prints how many GBIF records are left after cleaning, and the size,
    missing values, and variable summaries of the cleaned data.
    """
    print_header('GBIF occurrences')
    print(f'{len(raw):,} records in bounding box -> {len(gbif):,} inside WA')
    print(f'{len(gbif):,} rows x {len(raw.columns)} columns')
    print(cd.missing_summary(gbif).to_string())
    summary = cd.seven_number_summary(
        gbif, ['year', 'coordinateUncertaintyInMeters', 'decimalLatitude',
               'decimalLongitude'])
    print(summary.round(2).to_string())
    cd.print_categorical(gbif, ['basisOfRecord', 'institutionCode'])

    uncertainty = gbif['coordinateUncertaintyInMeters']
    over_1_km = (uncertainty > 1000).mean()
    over_5_km = (uncertainty > 5000).mean()
    print(f'Uncertainty > 1 km: {over_1_km:.1%}, > 5 km: {over_5_km:.1%}')
    recent = (gbif['year'] >= 2015).mean()
    print(f'Observed 2015 or later: {recent:.1%}')
    print(gbif['year'].value_counts().sort_index().to_string())


def summarize_wui(classes: pd.DataFrame) -> None:
    """
    Prints the WUI attribute table and the result of the raster
    completeness check.
    """
    print_header('WADNR Wildland-Urban Interface raster')
    print(classes.to_string(index=False))
    check = cd.check_wui_complete(cd.WUI_TIF, classes)
    rows, cols = check['shape']
    nodata_share = check['n_nodata'] / (rows * cols)
    print(f'{rows:,} x {cols:,} cells; NoData {check["n_nodata"]:,} '
          f'({nodata_share:.1%})')
    area_share = check['area_km2'] / cd.WA_AREA_KM2
    print(f'Classified area {check["area_km2"]:,.0f} km^2 '
          f'({area_share:.2%} of WA)')


def summarize_roads(roads: gpd.GeoDataFrame,
                    grid: gpd.GeoDataFrame) -> None:
    """
    Prints the size, missing values, and summaries of the road segments,
    and of the road length and density per grid cell.
    """
    print_header('WSDOT county roads')
    # The columns from the original file, without 'length_m'
    source_columns = [c for c in roads.columns
                      if c not in ['geometry', 'length_m']]
    print(f'{len(roads):,} rows x {len(source_columns)} columns')
    print(cd.missing_summary(roads).to_string())
    bad_geometry = roads.geometry.isna() | roads.geometry.is_empty
    print('Missing or empty geometries:', bad_geometry.sum())
    print(f'Total length: {roads["length_m"].sum() / 1000:,.0f} km')
    summary = cd.seven_number_summary(roads, ['length_m'])
    print(summary.round(2).to_string())

    no_road = (grid['road_km'] == 0).sum()
    print(f'{len(grid):,} grid cells; {no_road:,} with no county road')
    summary = cd.seven_number_summary(
        grid, ['road_km', 'road_density_km2', 'cougar_count',
               'incident_count'])
    print(summary.round(3).to_string())


def summarize_joins(gbif: gpd.GeoDataFrame, incidents: gpd.GeoDataFrame,
                    grid: gpd.GeoDataFrame) -> None:
    """
    Prints the WUI groups and distance summaries of the GBIF and WDFW
    points, the median distance to road for precisely located GBIF
    records, and how many grid cells have a GBIF record.
    """
    print_header('Joined data')
    for name, points in zip(['GBIF', 'WDFW'], [gbif, incidents]):
        print('-- ' + name + ' --')
        print(points['wui_group'].value_counts().to_string())
        summary = cd.seven_number_summary(points, ['dist_to_road_m',
                                                   'dist_to_wui_m'])
        print(summary.round(1).to_string())
        medians = points.groupby('wui_group')['dist_to_road_m'].median()
        print(medians.round(1).to_string())

    precise = gbif[gbif['coordinateUncertaintyInMeters'] <= PRECISE_M]
    print(f'GBIF located within {PRECISE_M} m, median distance to road:')
    by_group = precise.groupby('wui_group')['dist_to_road_m']
    print(by_group.agg(['median', 'size']).round(0).to_string())

    has_record = grid['cougar_count'] > 0
    print(f'Cells with a GBIF record: {has_record.sum()} of {len(grid):,} '
          f'({has_record.mean():.1%})')


def summarize_validity(gbif: gpd.GeoDataFrame,
                       incidents: gpd.GeoDataFrame,
                       grid: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Prints the assumption checks for the RQ1 and RQ2 tests, and returns the
    table from validity.presence_by_density for its figure.
    """
    print_header('Result Validity assumption checks')
    for name, points in zip(['GBIF', 'WDFW'], [gbif, incidents]):
        print('-- RQ1, ' + name + ' --')
        table = validity.distance_assumptions(points)
        # Print each number with 3 significant digits
        print(table.to_string(float_format='{:.3g}'.format))
        print(f'Levene p = {validity.levene_p(points):.2e}')

    print('-- RQ2 --')
    no_records = (grid['cougar_count'] == 0).mean()
    no_road = (grid['road_density_km2'] == 0).sum()
    print(f'Cells with zero records: {no_records:.1%}; '
          f'cells with zero road: {no_road}')
    table = validity.presence_by_density(grid)
    print(table.round(3).to_string())
    return table


def join_landscape(name: str, points: gpd.GeoDataFrame,
                   roads: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Returns a copy of `points` with the WUI columns from
    spatial.add_wui_columns and the distance to the nearest county road
    ('dist_to_road_m'). Prints how many WUI points were on a non-WUI cell
    of the smaller distance raster. `name` labels the printed line.
    """
    joined, mismatched = spatial.add_wui_columns(points, cd.WUI_TIF)
    joined['dist_to_road_m'] = spatial.nearest_distance_m(joined, roads)
    print(f'{name}: {mismatched} WUI points were outside WUI on the '
          'coarse distance raster (set to 0 m)')
    return joined


def save_figures(incidents: gpd.GeoDataFrame, gbif: gpd.GeoDataFrame,
                 grid: gpd.GeoDataFrame, presence: pd.DataFrame) -> None:
    """
    Saves the EDA figures used in the final report to FIGS_DIR.
    """
    os.makedirs(FIGS_DIR, exist_ok=True)
    figures.plot_incidents_per_type(
        incidents, FIGS_DIR + 'cougar_incidents_per_type.png')
    figures.plot_incidents_by_county(
        incidents, FIGS_DIR + 'incidents_by_county.png')
    figures.plot_road_density_map(grid, FIGS_DIR + 'road_density_grid.png')
    figures.plot_dist_to_road_by_wui(gbif, incidents,
                                     FIGS_DIR + 'dist_to_road_by_wui.png')
    figures.plot_presence_by_density(
        presence, FIGS_DIR + 'road_density_vs_presence.png')
    print()
    print('Saved 5 figures to ' + FIGS_DIR)


def run_eda() -> dict[str, gpd.GeoDataFrame | pd.DataFrame]:
    """
    Runs the whole EDA: loads the datasets, prints their summaries, joins
    the cougar records to the landscape layers and the grid, prints the
    assumption checks, and saves the EDA figures used in the final report.
    Returns the joined data in a dict with keys 'wa' (the state outline),
    'incidents', 'gbif', 'roads', 'classes' (the WUI attribute table), and
    'grid'.
    """
    wa = cd.load_wa_boundary()
    wa_geom = wa.geometry.iloc[0]
    incidents = cd.load_incidents()
    gbif_raw = cd.load_gbif_raw()
    gbif = cd.clean_gbif(gbif_raw, wa_geom)
    roads = cd.load_roads()
    classes = cd.load_wui_classes()

    summarize_incidents(incidents)
    summarize_gbif(gbif_raw, gbif)
    summarize_wui(classes)

    gbif = join_landscape('GBIF', gbif, roads)
    incidents = join_landscape('WDFW', incidents, roads)

    grid = spatial.make_grid(wa_geom)
    grid = spatial.add_road_density(grid, roads)
    grid = spatial.add_point_counts(grid, gbif, 'cougar_count')
    grid = spatial.add_point_counts(grid, incidents, 'incident_count')

    summarize_roads(roads, grid)
    summarize_joins(gbif, incidents, grid)
    presence = summarize_validity(gbif, incidents, grid)

    save_figures(incidents, gbif, grid, presence)
    return {'wa': wa, 'incidents': incidents, 'gbif': gbif, 'roads': roads,
            'classes': classes, 'grid': grid}


def main() -> None:
    run_eda()


if __name__ == '__main__':
    main()
