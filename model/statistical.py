"""Statistical baselines: spatial regression and ratio interpolation.

    python statistical.py --model spatial_regression --experiment rq1
"""
import numpy as np
from scipy.spatial import distance_matrix
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from common import centroids, district_of_subdistrict, rescale, run


def spatial_regression(data, train, test, seed=42):
    """One ridge regression over all sub-districts of the training tasks, with five covariates."""
    own = district_of_subdistrict(data)
    xy = centroids(data.dong_shapes)
    weights = 1.0 / (distance_matrix(centroids(data.gu_shapes), xy) + 1e-6)          # [25, 422]
    weights[own, np.arange(data.n_dong)] = 0
    weights = weights / weights.sum(0)
    size = np.array([len(data.groups[g]) for g in own])

    def covariates(tasks):
        gu = data.gu[tasks].numpy().astype(np.float64)
        n = len(tasks)
        return np.stack([gu[:, own], gu @ weights, np.tile((xy[:, 0] - 126.9) / 0.1, (n, 1)),
                         np.tile((xy[:, 1] - 37.5) / 0.1, (n, 1)), np.tile(1.0 / size, (n, 1))], axis=-1)

    scaler = StandardScaler()
    model = Ridge(alpha=1.0).fit(scaler.fit_transform(covariates(train).reshape(-1, 5)), data.dong[train].numpy().ravel())
    estimates = model.predict(scaler.transform(covariates(test).reshape(-1, 5))).reshape(len(test), data.n_dong)
    return rescale(np.maximum(estimates, 0), data.gu[test].numpy().astype(np.float64), data.groups)


def ratio_interpolation(data, train, test, seed=42):
    """Mean share of each sub-district over the training tasks times a distance-weighted mean of the district values."""
    own = district_of_subdistrict(data)
    gu, dong = data.gu[train].numpy(), data.dong[train].numpy()
    ratio = np.empty(data.n_dong)
    for g, members in enumerate(data.groups):
        positive = gu[:, g] > 0
        ratio[members] = (dong[positive][:, members] / gu[positive][:, [g]]).astype(np.float64).mean(0)
        ratio[members] /= ratio[members].sum()
    distance = distance_matrix(centroids(data.gu_shapes), centroids(data.dong_shapes))
    weights = np.exp(-distance / distance.mean(0))
    weights[own, np.arange(data.n_dong)] *= 2
    weights = weights / weights.sum(0)
    x = data.gu[test].numpy()
    return rescale((x.astype(np.float64) @ weights) * ratio, x.astype(np.float64), data.groups)


if __name__ == "__main__":
    run({"spatial_regression": spatial_regression, "ratio_interpolation": ratio_interpolation}, __doc__)
