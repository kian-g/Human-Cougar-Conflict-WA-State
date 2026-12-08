# Human-cougar conflict in Washington State

CSE 163 final project (Autumn 2026), Kian Giuliano. The final report explains
the research questions, methods, and results; this file explains how to
reproduce them.

## 1. Setup

Requires Python 3.11 or newer. From this folder:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` lists every library the code uses (numpy, pandas,
geopandas, pyogrio, shapely, rasterio, scipy, scikit-learn, matplotlib,
seaborn, plotly, requests) plus flake8 for style checks.

## 2. Data

All data goes in `data/`. Everything is already in the repository, so no
download is needed to reproduce the results.

| File | Source | How to get it again |
| --- | --- | --- |
| `Dangerous Incidents - Cougar.csv` | WDFW dangerous wildlife incidents | Exported from the WDFW web map (no direct download) |
| `WSDOT_-_County_Road_(CRAB).geojson` | WSDOT county roads (2024) | geo.wa.gov, Download → GeoJSON |
| `wui_wa_tif/wui.tif` (and its sidecar files) | WADNR Wildland-Urban Interface raster (2019) | WADNR open data, unzip into `data/wui_wa_tif/` |
| `gbif_cougar_wa.csv` | GBIF cougar occurrences | Downloaded automatically from the GBIF API if missing |
| `wa_boundary.geojson` | US Census state outlines | Downloaded automatically if missing |
| `wa_counties.geojson` | US Census county outlines | Downloaded automatically if missing |

The links to each source are in the Dataset section of the report.

## 3. Reproduce every result

Run all commands from this folder (the code uses paths relative to it).

```bash
python run_analysis.py
```

This takes about 1.5 minutes. It runs the EDA and then answers RQ1–RQ3:

- prints every summary, assumption check, test result, and model score
- saves every result table as a CSV file in `results/`
- saves every figure in the report as a PNG in `figs/`, plus the interactive
  RQ2 map `figs/rq2_grid_map.html` (open it in a web browser)

Every random step uses a fixed seed (163), so the numbers match the report
exactly on every run.

To run only the EDA (faster, about 15 seconds):

```bash
python run_eda.py
```

## 4. Tests

```bash
python test_eda.py
python test_analysis.py
```

Each prints `All tests passed` on success. Most tests use small examples
whose answers were worked out by hand; the last test in each file reads the
real files in `data/`, so set up the data first.

To check code style:

```bash
flake8 *.py
```

## 5. Files

Runnable programs:

- `run_analysis.py`: the main program. Runs the EDA, then RQ1 (distance
  bands, WUI vs. Wildland tests, and the same-class random-point
  comparison), RQ2 (Spearman correlations with permutation tests, including
  any-record and count-if-any), and RQ3 (model tuning, a random split, a
  block holdout, and importance). Prints all results and saves all tables
  and figures.
- `run_eda.py`: the exploratory data analysis. Loads the data, prints
  per-dataset summaries and assumption checks, joins the records to the
  WUI raster, roads, and grid, and saves the EDA figures. `run_analysis.py`
  calls it first.
- `test_eda.py`: tests for `cougar_data`, `spatial`, and `validity`.
- `test_analysis.py`: tests for `analysis`, `model`, and the RQ helpers in
  `spatial`.

Modules (imported by the programs above):

- `cougar_data.py`: loads and cleans the datasets (and downloads the GBIF
  records and Census outlines if they are missing); summary helpers.
- `spatial.py`: spatial joins. WUI class and distance for each point,
  distance to the nearest road, the 5 km grid, road density and point counts
  per cell, per-cell WUI features, random background points, each cell's
  county, and 50 km blocks.
- `validity.py`: assumption checks for the RQ1 and RQ2 tests (normality,
  variance, presence by road density bin, Wilson intervals).
- `analysis.py`: RQ1 and RQ2 statistics. Distance band counts, robustness
  subsets, Mann–Whitney and Welch tests with rank-biserial effect sizes,
  a comparison of records with random points in the same land class,
  Spearman correlation (the count in every cell, whether a cell has any
  record, and the count only in cells that already have one), and global
  and within-block permutation tests.
- `model.py`: RQ3 machine learning. Features and labels, a random
  stratified split and a split that holds out whole blocks of cells,
  grid searches for a random forest and an RBF SVM, test-set scores,
  bootstrap intervals, grouped permutation importance, and out-of-fold
  predictions.
- `figures.py`: one function per EDA figure, and the shared colors and
  sizes.
- `result_figures.py`: one function per RQ1–RQ3 figure, and the
  interactive Plotly map.

Other files:

- `requirements.txt`: the libraries to install (see Setup).
- `eda.tex`, `eda.pdf`: the EDA report (Part 2).
- `further_reading.txt`: a reference collected during the project.
- `results/`, `figs/`: outputs of `run_analysis.py` (safe to delete; they are
  recreated on every run).
