"""Machine learning baselines: random forest and support vector regression.

Each task is one sample. The models predict the ratio of every sub-district value to its district value.

    python MLbased.py --model random_forest --experiment rq1
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from common import centroids, district_of_subdistrict, run


def city_features(data, tasks):
    """104 features of each task: 10 statistics of the district values, 3 of their location, 91 layer means."""
    xy = centroids(data.gu_shapes)
    layer_means = np.array([layer.mean() for layer in data.layers.numpy()])
    rows = []
    for t in tasks:
        gu = data.gu[t]
        x = gu.numpy()
        statistics = [gu.mean().item(), gu.std().item(), gu.max().item(), gu.min().item(), gu.sum().item(),
                      np.percentile(x, 25), np.percentile(x, 50), np.percentile(x, 75), (x > x.mean()).mean(), np.var(x)]
        x = x.astype(np.float64)
        centre = (xy * x[:, None]).sum(0) / x.sum()
        spread = (np.sqrt(((xy - centre) ** 2).sum(1)) * x).sum() / x.sum()
        rows.append(np.concatenate([statistics, centre, [spread], layer_means]))
    return np.array(rows)


def ratio_model(regressor, data, train, test):
    """Predicts the ratio of every sub-district to its district and normalises the ratios within each district."""
    own = district_of_subdistrict(data)
    gu, dong = data.gu[train].numpy(), data.dong[train].numpy()
    denominator = gu[:, own]
    ratios = np.where(denominator > 0, dong / np.where(denominator > 0, denominator, 1), 0).astype(np.float64)
    scaler = StandardScaler()
    regressor.fit(scaler.fit_transform(city_features(data, train)), ratios)
    predicted = np.maximum(regressor.predict(scaler.transform(city_features(data, test))), 0)
    x = data.gu[test].numpy().astype(np.float64)
    estimates = np.zeros((len(test), data.n_dong))
    for g, members in enumerate(data.groups):
        total = predicted[:, members].sum(1, keepdims=True)
        shares = np.where(total > 0, predicted[:, members] / np.where(total > 0, total, 1), 1 / len(members))
        estimates[:, members] = x[:, [g]] * shares
    return estimates


def random_forest(data, train, test, seed=42):
    forest = RandomForestRegressor(n_estimators=100, max_depth=20, min_samples_split=5, min_samples_leaf=2,
                                   random_state=seed)
    return ratio_model(MultiOutputRegressor(forest, n_jobs=-1), data, train, test)


def support_vector_regression(data, train, test, seed=42):
    return ratio_model(MultiOutputRegressor(SVR(kernel="rbf", C=1.0, gamma="scale", cache_size=1000), n_jobs=-1),
                        data, train, test)


if __name__ == "__main__":
    run({"random_forest": random_forest, "support_vector_regression": support_vector_regression}, __doc__)
