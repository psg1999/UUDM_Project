"""Rule-based baselines: uniform distribution, population-weighted distribution and dasymetric mapping.

    python rulebased.py --model dasymetric --experiment rq1

Dasymetric mapping: for each task, x_g ~ sum_c A_gc rho_c is solved for non-negative densities rho of the land-use classes,
where A holds the class areas of the 25 districts (data/land_use_areas.csv). The sub-district estimates sum_c A_dc rho_c
are rescaled to the district value. The land-use layer, the merging of rare classes and the ridge penalty toward the
city-wide mean density are chosen among 76 settings on the training tasks of the split.
"""
import csv
import os

import numpy as np
from scipy.optimize import nnls

from common import DATA_DIR, r2, run

LAYERS = ("A11", "A16", "A18", "A20")     # land category, zoning, land-use status, terrain height
SETTINGS = [("all", 0.0, np.inf)] + [(layer, rare, penalty) for layer in LAYERS + ("all",)
                                     for rare in (0.0, 0.01, 0.03) for penalty in (0.0, 0.01, 0.1, 1.0, 10.0)]
_cache = {}


def uniform(data, train, test, seed=42):
    """Equal shares within each district."""
    estimates = np.zeros((len(test), data.n_dong), dtype=np.float32)
    for g, members in enumerate(data.groups):
        estimates[:, members] = data.gu[test].numpy()[:, [g]] / len(members)
    return estimates


def population_weighted(data, train, test, seed=42):
    """Shares of the registered population, summed over the total population tasks of the training set."""
    tasks = [i for i in train if data.categories[i] == "total_population"]
    if not tasks:
        return None                          # cannot be applied when the total population is held out
    population = np.zeros(data.n_dong)
    for i in tasks:
        population += data.dong[i].numpy() * (data.city_sum[i] / 10000)
    estimates = np.zeros((len(test), data.n_dong), dtype=np.float32)
    for g, members in enumerate(data.groups):
        estimates[:, members] = data.gu[test].numpy()[:, [g]] * (population[members] / population[members].sum())
    return estimates


def read_areas(data, path=os.path.join(DATA_DIR, "land_use_areas.csv")):
    """Class names, class areas [422, 89] and total areas [422] (km2), in the order of data.dong_codes."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = {r["subdistrict"]: r for r in csv.DictReader(f)}
    classes = [c for c in next(iter(rows.values())) if c not in ("subdistrict", "total")]
    areas = np.array([[float(rows[code][c]) for c in classes] for code in data.dong_codes])
    return classes, areas, np.array([float(rows[code]["total"]) for code in data.dong_codes])


def design(layer, rare, classes, areas):
    """Class areas of a setting. Classes below the share `rare` of the mapped area are merged into one."""
    columns = []
    for name in LAYERS if layer == "all" else (layer,):
        index = [i for i, c in enumerate(classes) if c.startswith(name)]
        share = areas[:, index].sum(0) / areas[:, index].sum(0).sum()
        columns += [areas[:, i] for i, s in zip(index, share) if s >= rare]
        merged = [i for i, s in zip(index, share) if s < rare]
        if merged:
            columns.append(areas[:, merged].sum(1))
    return np.stack(columns, 1)


def estimate(x, D, G, penalty, groups, total_area):
    """Estimates [422] of one task from its district values x. D, G: class areas of the sub-districts and districts."""
    n_classes = G.shape[1]
    mean_value, mean_area = x.mean(), G.sum(1).mean()
    if np.isinf(penalty):
        relative_density = np.ones(n_classes)                          # areal weighting
    else:
        A, b = G / mean_area, x / mean_value
        if penalty > 0:
            A = np.vstack([A, np.sqrt(penalty) * np.eye(n_classes)])
            b = np.concatenate([b, np.sqrt(penalty) * np.ones(n_classes)])
        relative_density, _ = nnls(A, b, maxiter=50 * n_classes)
    y = D @ (relative_density * mean_value / mean_area)
    out = np.zeros_like(y)
    for g, members in enumerate(groups):
        total = y[members].sum()
        out[members] = (y[members] * x[g] / total if total > 0
                        else x[g] * total_area[members] / total_area[members].sum())
    return out


def _all_estimates(data):
    """Estimates of every setting for every task [76, 518, 422]; a task uses only its own district values."""
    if id(data) not in _cache:
        classes, areas, total_area = read_areas(data)
        gu = data.gu.numpy().astype(np.float64)
        out = np.zeros((len(SETTINGS), len(gu), data.n_dong), np.float32)
        for s, (layer, rare, penalty) in enumerate(SETTINGS):
            D = design(layer, rare, classes, areas)
            G = np.stack([D[members].sum(0) for members in data.groups])
            for t, x in enumerate(gu):
                out[s, t] = estimate(x, D, G, penalty, data.groups, total_area)
        _cache[id(data)] = out
    return _cache[id(data)]


def dasymetric(data, train, test, seed=42):
    estimates = _all_estimates(data)
    observed = data.dong[train].numpy().astype(np.float64).ravel()
    scores = [r2(observed, e[train].ravel()) for e in estimates]
    return estimates[int(np.argmax(scores))][test]


if __name__ == "__main__":
    run({"uniform": uniform, "population_weighted": population_weighted, "dasymetric": dasymetric}, __doc__)
