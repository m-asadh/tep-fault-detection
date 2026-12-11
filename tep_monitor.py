"""Shared building blocks for the TEP fault-monitoring pipeline.

Every script imports from here, so the normal-operation model, the alarm
limits, the alarm rule and the classifier features are defined in one place.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier

DATA = Path("DATA")
RESULTS = Path("results")
FIGURES = Path("figures")

TRAIN_ONSET = 20        # training runs: the fault starts after reading 20
TEST_ONSET = 160        # testing runs: the fault starts after reading 160
VARIANCE_TARGET = 0.90  # keep the fewest components explaining this share of normal variance
ALPHA = 0.01            # target false-alarm rate per statistic
CONFIRM = 3             # consecutive flagged readings needed to confirm an alarm
WINDOW = 20             # readings per classifier window
FAULTS = range(1, 21)


# ---------- data ----------

def load(name, filters=None):
    """Read one converted parquet file, sorted by fault, run and reading."""
    d = pd.read_parquet(DATA / f"{name}.parquet", filters=filters)
    return d.sort_values(["faultNumber", "simulationRun", "sample"]).reset_index(drop=True)


def sensor_columns(df):
    """The 52 process variables: 41 measurements (xmeas) and 11 manipulated variables (xmv)."""
    return [c for c in df.columns if c.startswith(("xmeas", "xmv"))]


def by_run(values, df):
    """Reshape a per-reading array into (runs, readings), checking every run is complete."""
    counts = df.groupby(["faultNumber", "simulationRun"]).size()
    if counts.nunique() != 1:
        raise ValueError("Runs have different lengths: the data file is incomplete.")
    return np.asarray(values).reshape(len(counts), counts.iloc[0])


# ---------- detection ----------

class PCAMonitor:
    """PCA model of normal operation with Hotelling's T² and SPE alarm limits."""

    def __init__(self, variance_target=VARIANCE_TARGET, alpha=ALPHA):
        self.variance_target = variance_target
        self.alpha = alpha

    def fit(self, normal):
        self.sensors = sensor_columns(normal)
        self.mean = normal[self.sensors].mean().values
        self.std = normal[self.sensors].std().values
        self.pca = PCA().fit(self.scale(normal))

        cumulative = np.cumsum(self.pca.explained_variance_ratio_)
        self.k = int(np.argmax(cumulative >= self.variance_target)) + 1
        self.kept = self.pca.explained_variance_[:self.k]
        self.dropped = self.pca.explained_variance_[self.k:]

        # T²: chi-square with k degrees of freedom
        self.t2_limit = chi2.ppf(1 - self.alpha, self.k)
        # SPE: Box's scaled chi-square, from the variance of the discarded components
        theta1, theta2 = self.dropped.sum(), (self.dropped ** 2).sum()
        self.spe_limit = theta2 / theta1 * chi2.ppf(1 - self.alpha, theta1 ** 2 / theta2)
        return self

    def scale(self, data):
        """Standardise with the fault-free training mean and standard deviation."""
        x = data[self.sensors].values if isinstance(data, pd.DataFrame) else np.asarray(data)
        return (x - self.mean) / self.std

    def statistics(self, data):
        """Return (T², SPE) for every reading in data."""
        z = self.scale(data)
        scores = self.pca.transform(z)[:, :self.k]
        t2 = (scores ** 2 / self.kept).sum(axis=1)
        rebuilt = scores @ self.pca.components_[:self.k] + self.pca.mean_
        spe = ((z - rebuilt) ** 2).sum(axis=1)
        return t2, spe

    def flags(self, data):
        """True for every reading where T² or SPE is over its limit."""
        t2, spe = self.statistics(data)
        return (t2 > self.t2_limit) | (spe > self.spe_limit)


def confirm(flags, n=CONFIRM):
    """(runs, readings) array: a reading is a confirmed alarm if it and the
    n-1 readings before it are all flagged."""
    out = flags.copy()
    for lag in range(1, n):
        out[:, lag:] &= flags[:, :-lag]
    out[:, :n - 1] = False
    return out


# ---------- classification ----------

def window_stats(rows):
    """Per-variable mean and standard deviation of one window: 104 features."""
    return np.hstack([rows.mean(axis=0), rows.std(axis=0)])


def window_features(df, start, window=WINDOW):
    """Cut every run into non-overlapping windows from reading `start` on."""
    sensors = sensor_columns(df)
    X, y = [], []
    for (fault, _), g in df.groupby(["faultNumber", "simulationRun"]):
        x = g[sensors].values[start:]
        n = len(x) // window
        x = x[:n * window].reshape(n, window, len(sensors))
        X.append(np.hstack([x.mean(axis=1), x.std(axis=1)]))
        y.extend([int(fault)] * n)
    return np.vstack(X), np.array(y)


def training_windows(normal_runs=500, fault_runs=50):
    Xa, ya = window_features(load("FaultFree_Training", [("simulationRun", "<=", normal_runs)]), 0)
    Xb, yb = window_features(load("Faulty_Training", [("simulationRun", "<=", fault_runs)]), TRAIN_ONSET)
    return np.vstack([Xa, Xb]), np.concatenate([ya, yb])


def testing_windows(runs=50):
    Xc, yc = window_features(load("FaultFree_Testing", [("simulationRun", "<=", runs)]), TEST_ONSET)
    Xd, yd = window_features(load("Faulty_Testing", [("simulationRun", "<=", runs)]), TEST_ONSET)
    return np.vstack([Xc, Xd]), np.concatenate([yc, yd])


def train_forest(X, y, seed=0):
    return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed).fit(X, y)
