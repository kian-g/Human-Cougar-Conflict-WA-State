"""
Kian Giuliano
CSE 163 Final Project: Human-Cougar Conflict in Washington State

This file has the machine learning for RQ3: predicting whether a 5 km grid
cell has at least one GBIF cougar record from its county road density, WUI
share, and structure density level.

Only about 3.6% of cells have a record, so the models use a stratified
train/test split, balanced class weights, and the area under the
precision-recall curve (PR-AUC, also called average precision) to pick and
judge models. A model that guesses at random has a PR-AUC equal to the
share of positive cells. A second split keeps whole blocks of neighboring
cells together, so the same block is never in both the training set and
the test set.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, GroupShuffleSplit,
                                     StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FEATURES = ['road_density_km2', 'wui_share', 'structure_level']
# WUI share and structure density both come from the WUI raster and are
# correlated, so permutation importance shuffles them together
FEATURE_GROUPS = {
    'Road density': ['road_density_km2'],
    'WUI share and structure density': ['wui_share', 'structure_level'],
}
TEST_SIZE = 0.2
N_FOLDS = 5

RF_GRID = {
    'max_depth': [3, 5, 8, None],
    'min_samples_leaf': [5, 20, 50, 100, 200],
}
SVM_GRID = {
    'svc__C': [0.1, 1, 10, 100],
    'svc__gamma': ['scale', 0.1, 1, 10],
}


def make_xy(grid: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Returns a tuple (x, y) for the grid cells: `x` is a DataFrame of the
    columns in FEATURES, and `y` is 1 for cells with at least one GBIF
    record ('cougar_count' >= 1) and 0 otherwise.
    """
    x = grid[FEATURES]
    y = (grid['cougar_count'] >= 1).astype(int)
    return x, y


def split(x: pd.DataFrame, y: pd.Series,
          seed: int) -> tuple[pd.DataFrame, pd.DataFrame,
                              pd.Series, pd.Series]:
    """
    Returns (x_train, x_test, y_train, y_test) from a train/test split
    that puts TEST_SIZE of the cells in the test set and keeps the share of
    positive cells the same in both.
    """
    return train_test_split(x, y, test_size=TEST_SIZE, stratify=y,
                            random_state=seed)


def split_by_block(x: pd.DataFrame, y: pd.Series, blocks: pd.Series,
                   seed: int) -> tuple[pd.DataFrame, pd.DataFrame,
                                       pd.Series, pd.Series]:
    """
    Returns (x_train, x_test, y_train, y_test) like split, except every
    value in `blocks` is entirely in the training set or entirely in the
    test set. `blocks` lines up with the rows of `x`. TEST_SIZE is the
    share of blocks held out, not the share of rows, so the test set is
    only about a fifth of the cells when blocks have similar numbers of
    cells.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE,
                                 random_state=seed)
    train_idx, test_idx = next(splitter.split(x, y, groups=blocks))
    return (x.iloc[train_idx], x.iloc[test_idx],
            y.iloc[train_idx], y.iloc[test_idx])


def tune_models(x_train: pd.DataFrame, y_train: pd.Series,
                seed: int) -> dict[str, BaseEstimator]:
    """
    Fits three models on the training data and returns them in a dict:
    - 'Baseline': a DummyClassifier that gives every cell the training
      share of positive cells
    - 'Random forest' and 'RBF SVM': each the best model from a grid search
      over RF_GRID or SVM_GRID with N_FOLDS-fold stratified cross
      validation, scored by PR-AUC, with balanced class weights. The SVM
      standardizes the features first.
    The grid searches are GridSearchCV objects, so their best_params_ and
    best_score_ give the chosen settings and cross-validated PR-AUC.
    """
    folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    forest = RandomForestClassifier(n_estimators=300,
                                    class_weight='balanced',
                                    random_state=seed, n_jobs=-1)
    svm = make_pipeline(StandardScaler(),
                        SVC(kernel='rbf', class_weight='balanced'))

    models = {'Baseline': DummyClassifier(strategy='prior')}
    models['Random forest'] = GridSearchCV(forest, RF_GRID, cv=folds,
                                           scoring='average_precision')
    models['RBF SVM'] = GridSearchCV(svm, SVM_GRID, cv=folds,
                                     scoring='average_precision', n_jobs=-1)
    for model in models.values():
        model.fit(x_train, y_train)
    return models


def positive_scores(model: BaseEstimator, x: pd.DataFrame) -> np.ndarray:
    """
    Returns the model's score for each row of `x`, where a higher score
    means the model thinks the cell is more likely to have a record: the
    SVM's decision function, or the predicted probability of class 1 for
    models with no decision function.
    """
    if hasattr(model, 'decision_function'):
        return model.decision_function(x)
    return model.predict_proba(x)[:, 1]


def evaluate(models: dict[str, BaseEstimator], x_test: pd.DataFrame,
             y_test: pd.Series) -> pd.DataFrame:
    """
    Returns a DataFrame with one row per model in `models`, giving its
    ROC-AUC and PR-AUC on the test set.
    """
    rows = {}
    for name, model in models.items():
        scores = positive_scores(model, x_test)
        rows[name] = {
            'roc_auc': roc_auc_score(y_test, scores),
            'pr_auc': average_precision_score(y_test, scores),
        }
    return pd.DataFrame(rows).T


def bootstrap_pr_auc(y: pd.Series, scores: np.ndarray, n_boot: int,
                     seed: int) -> tuple[float, float]:
    """
    Returns a 95% bootstrap interval (low, high) for the PR-AUC of
    `scores` against the labels `y`. Each of the `n_boot` resamples draws
    the positive and negative cells separately, so every resample has the
    same number of positives as `y`.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(y)
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    values = np.empty(n_boot)
    for i in range(n_boot):
        rows = np.concatenate([
            rng.choice(positives, len(positives)),
            rng.choice(negatives, len(negatives)),
        ])
        values[i] = average_precision_score(labels[rows], scores[rows])
    low, high = np.percentile(values, [2.5, 97.5])
    return low, high


def grouped_permutation_importance(model: BaseEstimator, x: pd.DataFrame,
                                   y: pd.Series,
                                   groups: dict[str, list[str]],
                                   n_repeats: int,
                                   seed: int) -> pd.DataFrame:
    """
    Returns a DataFrame with one row per group in `groups` (a dict from a
    name to a list of columns of `x`), giving how much the model's PR-AUC
    drops when the rows of that group's columns are shuffled together:
    the mean ('mean_drop') and standard deviation ('sd_drop') over
    `n_repeats` shuffles. Shuffling a group's columns with the same order
    keeps their values paired, so correlated features are judged together.
    """
    rng = np.random.default_rng(seed)
    base = average_precision_score(y, positive_scores(model, x))
    rows = {}
    for name, columns in groups.items():
        drops = np.empty(n_repeats)
        for i in range(n_repeats):
            shuffled = x.copy()
            order = rng.permutation(len(x))
            shuffled[columns] = x[columns].to_numpy()[order]
            score = average_precision_score(y,
                                            positive_scores(model, shuffled))
            drops[i] = base - score
        rows[name] = {'mean_drop': drops.mean(), 'sd_drop': drops.std()}
    return pd.DataFrame(rows).T


def out_of_fold_probabilities(model: BaseEstimator, x: pd.DataFrame,
                              y: pd.Series, seed: int) -> np.ndarray:
    """
    Returns, for every row of `x`, the probability of class 1 predicted by
    a copy of `model` (an unfitted estimator) that was trained on the other
    N_FOLDS - 1 folds, so no cell is scored by a model that saw it.
    """
    folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    probabilities = cross_val_predict(model, x, y, cv=folds,
                                      method='predict_proba')
    return probabilities[:, 1]
