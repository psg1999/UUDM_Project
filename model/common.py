"""Data, splits, accuracy measures and the training loop shared by all models.

A task is the downscaling of one indicator from the 25 districts (gu) to the 422 sub-districts (dong) of Seoul.

Experiments
    rq1  five-fold cross-validation over the 518 tasks. Neural models: 50 epochs; the learning rate is halved when the
         validation loss has not decreased for five epochs; the epoch with the highest validation R2 is evaluated.
    rq2  leave-one-domain-out: one whole category is held out. Neural models: 100 epochs with a fixed learning rate; the
         last epoch is evaluated ("test"), and additionally the epoch with the highest R2 on the validation category
         ("test_best_validation", Appendix B of the paper).
"""
import argparse
import copy
import csv
import json
import os
import random
from collections import namedtuple

import cv2
import numpy as np
import torch
from PIL import Image
from shapely.geometry import shape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

GRID = 64                     # raster layers, masks and heatmaps are 64 x 64
CITY_TOTAL = 10_000.0         # every indicator is rescaled so that Seoul sums to 10,000
N_LAYERS = 91                 # channels of the raster input
# Channel of a population layer. It is always zero, because the layer would leak the target; no file is needed for it.
# The 90 other channels are the raster layers described in the paper.
ZERO_LAYERS = ("defacto_population.png",)

# Held-out categories of the leave-one-domain-out experiment, in the order of Table 6
CATEGORIES = {
    "defacto_age_gender": "De facto Population by Age and Gender",
    "defacto_temporal": "Temporal De facto Population",
    "single_person_households": "Single-Person Households",
    "citizen_living_data": "Citizen Living Data",
    "total_population": "Total Population",
    "employees": "Employees",
    "electricity": "Electricity Consumption",
    "business_establishments": "Business Establishments",
    "basic_living_recipients": "Basic Living Recipients",
    "public_transport": "Public Transport",
    "vehicle_registrations": "Vehicle Registrations",
    "foreign_residents": "Foreign Residents",
    "public_bicycles": "Public Bicycles",
    "gas": "Gas Consumption",
}


def _polygons(geometry):
    return [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)


class CityGrid:
    """64 x 64 masks of Seoul, its districts and its sub-districts, on the longitude/latitude extent of the districts."""

    def __init__(self, gu_shapes, dong_shapes):
        xy = np.array([c[:2] for g in gu_shapes.values() for p in _polygons(g) for c in p.exterior.coords])
        self.min_x, self.min_y = xy.min(0)
        self.max_x, self.max_y = xy.max(0)
        self.seoul = self._mask(gu_shapes.values())
        self.gu = {code: self._mask([g]) for code, g in gu_shapes.items()}
        self.dong = {code: self._mask([g]) for code, g in dong_shapes.items()}

    def _mask(self, geometries):
        mask = np.zeros((GRID, GRID), dtype=np.uint8)
        for geometry in geometries:
            for polygon in _polygons(geometry):
                pixels = [(int((x - self.min_x) / (self.max_x - self.min_x) * (GRID - 1)),
                           int((1 - (y - self.min_y) / (self.max_y - self.min_y)) * (GRID - 1)))
                          for x, y, *_ in polygon.exterior.coords]
                cv2.fillPoly(mask, [np.array(pixels, dtype=np.int32)], 1)
        return mask.astype(np.float32)


class UrbanData:
    """All tasks and raster layers in memory.

    names, categories   label and category of each task; tasks are sorted by label, which fixes the splits
    gu [518, 25]        district values x (city total 10,000), float32
    dong [518, 422]     sub-district values y (same scale; they add up to the district values), float32
    heatmap [518, 1, 64, 64]   district values scaled to 0-1 and drawn on the map (Z)
    city_sum [518]      city total in the original unit
    layers [91, 64, 64]        raster layers M, masked to Seoul
    patterns [422, 91]         mean of every raster layer in each sub-district (P)
    groups              for each district, the indices of its sub-districts
    """

    def __init__(self, data_dir=DATA_DIR):
        with open(os.path.join(data_dir, "district_stat.geojson"), encoding="utf-8") as f:
            gu_features = json.load(f)["features"]
        with open(os.path.join(data_dir, "subdistrict_stat.geojson"), encoding="utf-8") as f:
            dong_features = json.load(f)["features"]
        with open(os.path.join(data_dir, "indicators.csv"), encoding="utf-8-sig") as f:
            indicators = sorted(csv.DictReader(f), key=lambda r: r["label"])
        self.names = [r["label"] for r in indicators]
        self.categories = np.array([r["category"] for r in indicators])
        columns = [r["column"] for r in indicators]

        gu_by_code = {str(f["properties"]["sgg"]): f for f in gu_features}
        self.dong_codes = [str(f["properties"]["adm_cd2"]) for f in dong_features]
        gu_of_dong = [str(f["properties"]["sgg"]) for f in dong_features]
        self.gu_codes = list(dict.fromkeys(gu_of_dong))
        self.groups = [[j for j, g in enumerate(gu_of_dong) if g == code] for code in self.gu_codes]
        self.n_gu, self.n_dong = len(self.gu_codes), len(self.dong_codes)
        assert (len(columns), self.n_gu, self.n_dong) == (518, 25, 422)

        self.gu_shapes = {code: shape(gu_by_code[code]["geometry"]) for code in self.gu_codes}
        self.dong_shapes = {c: shape(f["geometry"]) for c, f in zip(self.dong_codes, dong_features)}
        # The extent and the city mask do not depend on the order of the districts
        self.grid = CityGrid(self.gu_shapes, self.dong_shapes)

        gu, dong, city_sum = [], [], []
        for column in columns:
            x = [float(gu_by_code[code]["properties"][column] or 0) for code in self.gu_codes]
            y = [float(f["properties"][column] or 0) for f in dong_features]
            total = sum(x) + 1e-8
            for value, members in zip(x, self.groups):          # sub-districts add up to the published district value
                subtotal = sum(y[j] for j in members)
                if subtotal > 0:
                    ratio = value / subtotal
                    for j in members:
                        y[j] = y[j] * ratio
            gu.append([(v / total) * CITY_TOTAL for v in x])
            dong.append([(v / total) * CITY_TOTAL for v in y])
            city_sum.append(total)
        self.gu = torch.tensor(gu, dtype=torch.float32)
        self.dong = torch.tensor(dong, dtype=torch.float32)
        self.city_sum = np.array(city_sum)
        self.heatmap = torch.tensor(np.stack([self._heatmap(x) for x in self.gu.numpy()])).unsqueeze(1)
        self.layer_names, self.layers = self._read_layers(os.path.join(data_dir, "raster_layers"))
        self.patterns = self._patterns()

    def __len__(self):
        return len(self.names)

    def _heatmap(self, x):
        low, high = x.min(), x.max()
        scaled = (x - low) / (high - low) if high > low else np.zeros_like(x)
        heatmap = np.zeros((GRID, GRID), dtype=np.float32)
        for code, value in zip(self.gu_codes, scaled):
            heatmap += self.grid.gu[code] * value
        return heatmap * self.grid.seoul

    def _read_layers(self, folder):
        files = sorted({f for f in os.listdir(folder) if f.lower().endswith(".png")} | set(ZERO_LAYERS))
        if len(files) != N_LAYERS:
            raise RuntimeError(f"expected {N_LAYERS - len(ZERO_LAYERS)} raster layers in {folder}, "
                               f"found {len(files) - len(ZERO_LAYERS)}")
        layers = []
        for name in files:
            if name in ZERO_LAYERS:
                layers.append(np.zeros((GRID, GRID), dtype=np.float32))
                continue
            image = Image.open(os.path.join(folder, name)).convert("L").resize((GRID, GRID))
            layers.append(np.array(image, dtype=np.float32) / 255.0 * self.grid.seoul)
        return files, torch.tensor(np.stack(layers))

    def _patterns(self):
        layers = self.layers.numpy()
        rows = []
        for code in self.dong_codes:
            mask = self.grid.dong[code]
            area = mask.sum() + 1e-8
            rows.append([(layer * mask).sum() / area for layer in layers])
        return torch.tensor(np.array(rows), dtype=torch.float32)


# ---------------------------------------------------------------------------------------------------------- splits
def kfold_split(n_tasks, fold, n_splits=5, val_fraction=0.15, seed=42):
    """Five-fold cross-validation over the tasks (RQ1). fold = 1..5; train and validation are split 85:15."""
    from sklearn.model_selection import KFold
    folds = list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.arange(n_tasks)))
    rest, test = folds[fold - 1]
    order = np.random.RandomState(seed).permutation(rest)
    n_train = int(len(order) * (1 - val_fraction))
    return sorted(order[:n_train].tolist()), sorted(order[n_train:].tolist()), sorted(test.tolist())


def validation_category(category):
    """Validation category of the leave-one-domain-out experiment; it is never trained on."""
    return "public_bicycles" if category == "public_transport" else "public_transport"


def leave_one_domain_out_split(categories, category):
    """One whole category is the test set (RQ2), another one the validation set, all other tasks are for training."""
    if category not in CATEGORIES:
        raise ValueError(f"unknown category {category!r}; choose from {list(CATEGORIES)}")
    validation = validation_category(category)
    test = [i for i, c in enumerate(categories) if c == category]
    val = [i for i, c in enumerate(categories) if c == validation]
    train = [i for i, c in enumerate(categories) if c not in (category, validation)]
    return train, val, test


# --------------------------------------------------------------------------------- helpers of the non-neural models
def rescale(estimates, gu, groups):
    """Multiply the estimates of each district so that they add up to the district value."""
    for t in range(len(estimates)):
        for g, members in enumerate(groups):
            total = estimates[t, members].sum()
            if total > 0:
                estimates[t, members] *= gu[t, g] / total
    return estimates


def centroids(shapes):
    return np.array([(s.centroid.x, s.centroid.y) for s in shapes.values()])


def district_of_subdistrict(data):
    out = np.empty(data.n_dong, dtype=int)
    for g, members in enumerate(data.groups):
        out[members] = g
    return out


# ------------------------------------------------------------------------------------------------------- accuracy
def r2(observed, predicted):
    residual = float(((observed - predicted) ** 2).sum())
    total = float(((observed - observed.mean()) ** 2).sum())
    return 1.0 - residual / total if total > 0 else float("nan")


def evaluate(predictions, targets):
    """R2, MSE, MAE and WAPE (%) over all sub-districts of all test tasks. predictions, targets: [n_tasks, 422]."""
    p = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if p.shape != y.shape or p.ndim != 2:
        raise ValueError(f"shapes differ: {p.shape} and {y.shape}")
    error = p - y
    return {"r2": r2(y.ravel(), p.ravel()), "mse": float((error ** 2).mean()), "mae": float(np.abs(error).mean()),
            "wape": float(100 * np.abs(error).sum() / np.abs(y).sum())}


# ------------------------------------------------------------------------------------------------------- training
EVALUATION_BATCH = 16
GRADIENT_NORM = 1.0

Settings = namedtuple("Settings", "epochs accumulate schedule")
RQ1 = Settings(epochs=50, accumulate=1, schedule=True)
RQ2 = Settings(epochs=100, accumulate=2, schedule=False)     # accumulate: batches for one update (UUDM, Meta-Learning)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def predict(model, data, tasks, device):
    """Estimates [n, 422]. For a test task, only its district values enter the model."""
    model.eval()
    parts = []
    with torch.no_grad():
        for i in range(0, len(tasks), EVALUATION_BATCH):
            batch = tasks[i:i + EVALUATION_BATCH]
            out = model(data.gu[batch].to(device), data.heatmap[batch].to(device))
            parts.append((out if isinstance(out, torch.Tensor) else out[0]).float().cpu().numpy())
    return np.concatenate(parts)


def train_and_predict(trainer_class, data, split, settings, seed=42, device="cuda", log=print):
    """Returns ({"test": estimates, ...}, information on the run, trained model).

    trainer_class(data, train, seed, device, settings) has .model, .optimizer, .run_epoch and .validation_loss."""
    train, val, test = split
    device = torch.device(device)
    trainer = trainer_class(data, train, seed, device, settings)
    model = trainer.model
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(trainer.optimizer, mode="min", factor=0.5, patience=5)
                 if settings.schedule else None)
    observed = data.dong[val].numpy()
    best_r2, best_epoch, best_state, history = -float("inf"), None, None, []
    for epoch in range(settings.epochs):
        trainer.run_epoch(epoch)
        estimates = predict(model, data, val, device)
        validation_loss, validation_r2 = trainer.validation_loss(estimates, observed), evaluate(estimates, observed)["r2"]
        if scheduler is not None:
            scheduler.step(validation_loss)
        if validation_r2 > best_r2:
            best_r2, best_epoch, best_state = validation_r2, epoch + 1, copy.deepcopy(model.state_dict())
        history.append({"epoch": epoch + 1, "validation_loss": validation_loss, "validation_r2": validation_r2})
        log(f"epoch {epoch + 1:3d}/{settings.epochs}  validation loss {validation_loss:.4f}  R2 {validation_r2:.4f}")
    predictions = {}
    if settings.schedule:                                     # RQ1: the epoch with the highest validation R2
        model.load_state_dict(best_state)
        predictions["test"] = predict(model, data, test, device)
    else:                                                     # RQ2: the last epoch, and the best validation epoch
        predictions["test"] = predict(model, data, test, device)
        last_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        predictions["test_best_validation"] = predict(model, data, test, device)
        model.load_state_dict(last_state)
    return predictions, {"best_validation_epoch": best_epoch, "best_validation_r2": best_r2, "history": history}, model


# ------------------------------------------------------------------------------------------------------ command line
def run(models, description):
    """Command line of all model files. models: {name: function or trainer class}; functions are called with
    (data, training tasks, test tasks, seed), trainer classes are trained with train_and_predict."""
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    if len(models) > 1:
        ap.add_argument("--model", required=True, choices=list(models))
    ap.add_argument("--experiment", default="rq1", choices=["rq1", "rq2"],
                    help="rq1: five-fold cross-validation, rq2: leave-one-domain-out")
    ap.add_argument("--fold", type=int, choices=range(1, 6), help="only this fold (rq1; default: all five)")
    ap.add_argument("--category", choices=list(CATEGORIES), help="only this held-out category (rq2; default: all 14)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="cuda or cpu (neural models; default: cuda if available)")
    ap.add_argument("--epochs", type=int, help="fewer epochs for a quick test")
    ap.add_argument("--output", help="folder for the test estimates and, for neural models, the weights")
    args = ap.parse_args()
    name = args.model if len(models) > 1 else next(iter(models))
    model = models[name]
    neural = isinstance(model, type)

    data = UrbanData()
    settings = RQ1 if args.experiment == "rq1" else RQ2
    if args.epochs:
        settings = settings._replace(epochs=args.epochs)
    if args.experiment == "rq1":
        splits = {f"fold{k}": kfold_split(len(data), k) for k in ([args.fold] if args.fold else range(1, 6))}
    else:
        splits = {c: leave_one_domain_out_split(data.categories, c) for c in ([args.category] if args.category else CATEGORIES)}

    scores = {}
    for split_name, (train, val, test) in splits.items():
        print(f"\n{name}, {split_name}: {len(train)} training, {len(val)} validation, {len(test)} test tasks", flush=True)
        if neural:
            estimates, _, trained = train_and_predict(model, data, (train, val, test), settings, args.seed, args.device)
        else:                                                      # these models do not use the validation tasks
            estimates = model(data, train, test, args.seed)
            if estimates is None:
                print("not applicable: no total population task in the training set")
                continue
            estimates = {"test": estimates}
        observed = data.dong[test].numpy()
        for state, e in estimates.items():
            m = evaluate(e, observed)
            scores.setdefault(state, []).append(m)
            print(f"{state}: R2 {m['r2']:.4f}  MSE {m['mse']:.2f}  MAE {m['mae']:.3f}  WAPE {m['wape']:.1f}%", flush=True)
        if args.output:
            os.makedirs(args.output, exist_ok=True)
            path = os.path.join(args.output, f"{name}_{args.experiment}_{split_name}_seed{args.seed}")
            np.savez_compressed(path + ".npz", tasks=np.array([data.names[i] for i in test]), targets=observed,
                                **{k: e.astype(np.float32) for k, e in estimates.items()})
            if neural:
                torch.save(trained.state_dict(), path + ".pt")
    for state, values in scores.items():
        if len(values) > 1:
            mean = {k: np.mean([m[k] for m in values]) for k in values[0]}
            print(f"\nmean over {len(values)} splits, {state}: R2 {mean['r2']:.4f}  MSE {mean['mse']:.2f}  "
                  f"MAE {mean['mae']:.3f}  WAPE {mean['wape']:.1f}%")
