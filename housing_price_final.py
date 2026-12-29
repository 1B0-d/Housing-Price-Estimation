#!/usr/bin/env python3
"""Housing Price Estimation — Final Exam Project.
Team: Ildar Savzikhanov and Olzhas Elshibay.

Real Ames/Kaggle data; no synthetic records. Run:
    python housing_price_final.py --data train.csv --output final_outputs

Tested on Python 3.12.14 (Linux, CPU).
Library versions: NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.10.8,
scikit-learn 1.8.0, PyTorch 2.10.0+cpu, SciPy 1.17.0,
threadpoolctl 3.6.0, and Pillow 12.3.0.

All eight model procedures use identical outer folds and the same 15 inputs.
Hyperparameters are selected inside each outer training partition. The ANN splits
its fitting partition again BEFORE preprocessing for early stopping, then refits
on that complete fitting partition for the selected number of epochs.
The original seed-42 292-row holdout is reused ONLY as a secondary benchmark.
It was already inspected at midterm and is NOT an untouched final test set.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import platform
import random
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import torch
from torch import nn
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (adjusted_rand_score, mean_absolute_error,
                             mean_squared_error, r2_score, silhouette_score)
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

SEED = 42
NUMERIC = ["GrLivArea", "LotArea", "LotFrontage", "TotalBsmtSF", "HouseAge",
           "TotRmsAbvGrd", "FullBath", "GarageCars", "Fireplaces", "WoodDeckSF",
           "OpenPorchSF", "OverallQual"]
CATEGORICAL = ["Neighborhood", "GarageType", "CentralAir"]
FEATURES = NUMERIC + CATEGORICAL
CLUSTER_FEATURES = ["GrLivArea", "LotArea", "TotalBsmtSF", "HouseAge",
                    "FullBath", "GarageCars", "Fireplaces", "OverallQual"]
CLUSTER_LOG = ["GrLivArea", "LotArea", "TotalBsmtSF"]
MODEL_ORDER = ["Mean baseline", "Linear Regression", "Decision Tree default",
               "Decision Tree tuned", "KNN default", "KNN tuned", "Ridge raw/log tuned",
               "ANN log-price"]
SOURCES = {
    "original": "https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data",
    "acquisition_page": "https://www.eecs.yorku.ca/~huijiang/MLF-Labs/Lab0_Preparation.html",
    "csv_mirror": "https://drive.google.com/file/d/1ATUfJGfaFjdZkWC2j46y_00iDQn_NLE8/view",
    "dictionary_mirror": "https://drive.google.com/file/d/1sSEHUamh5JJGxMvk17GkrgHBpzUf7Q-n/view",
    "nested_cv": "https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html",
    "leakage": "https://scikit-learn.org/stable/common_pitfalls.html",
    "pca": "https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html",
    "silhouette": "https://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_silhouette_analysis.html",
    "ann": "https://docs.pytorch.org/docs/stable/nn.html",
}


def serializable(obj):
    if isinstance(obj, (np.integer, np.floating)): return obj.item()
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, Path): return str(obj)
    if callable(obj): return getattr(obj, "__name__", str(obj))
    raise TypeError(f"Cannot serialize {type(obj)}")


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=serializable,
                                    allow_nan=False), encoding="utf-8")


def metrics(y, prediction):
    p = np.asarray(prediction, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if not np.isfinite(p).all(): raise ValueError("Non-finite model prediction")
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p)), "R2": float(r2_score(y, p))}


# 1. DATA AUDIT AND DETERMINISTIC FEATURE ENGINEERING ------------------------
def load_data(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read the original labeled CSV or its ZIP; never manufacture targets."""
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Place Kaggle train.csv beside this script, "
                                "or use --data with the original CSV/ZIP path. See README.")
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            matches = [n for n in z.namelist() if Path(n).name == "train.csv"]
            if len(matches) != 1: raise ValueError("ZIP must contain exactly one train.csv")
            raw = z.read(matches[0])
        from io import BytesIO
        df = pd.read_csv(BytesIO(raw))
    else:
        raw = path.read_bytes()
        df = pd.read_csv(path)
    required = set(NUMERIC + CATEGORICAL + ["Id", "SalePrice", "YearBuilt", "YrSold"]) - {"HouseAge"}
    if required - set(df): raise ValueError(f"Missing columns: {sorted(required-set(df))}")
    audit = {"rows_original": len(df), "columns_original": len(df.columns),
             "sha256_csv": hashlib.sha256(raw).hexdigest(),
             "exact_duplicates": int(df.duplicated().sum()),
             "missing_target": int(df.SalePrice.isna().sum()),
             "missing_frontage": int(df.LotFrontage.isna().sum()),
             "missing_garage_type": int(df.GarageType.isna().sum())}
    df = df.drop_duplicates().copy()
    if df.Id.isna().any() or df.Id.duplicated().any():
        raise ValueError("Missing or repeated Id after exact-duplicate removal")
    for name in sorted(required - set(CATEGORICAL)):
        df[name] = pd.to_numeric(df[name], errors="raise")
        if np.isinf(df[name].to_numpy(dtype=float)).any(): raise ValueError(f"Infinite {name}")
    if df.SalePrice.isna().any() or (df.SalePrice <= 0).any():
        raise ValueError("SalePrice must be observed and positive")
    df["HouseAge"] = df.YrSold - df.YearBuilt
    if (df.HouseAge < 0).any(): raise ValueError("Construction later than sale")
    for name in NUMERIC:
        if (df[name].dropna() < 0).any(): raise ValueError(f"Negative {name}")
    if not df.OverallQual.dropna().between(1, 10).all(): raise ValueError("Quality outside 1..10")
    for name in CATEGORICAL:
        df[name] = df[name].map(lambda v: v.strip() if isinstance(v, str) else v)
        df[name] = df[name].replace("", np.nan).astype(object)
    absent = df.GarageType.isna() & df.GarageCars.eq(0)
    df.loc[absent, "GarageType"] = "NoGarage"
    audit.update({"rows_used": len(df), "no_garage_recoded": int(absent.sum()),
                  "garage_type_unresolved": int(df.GarageType.isna().sum()),
                  "sale_year_min": int(df.YrSold.min()), "sale_year_max": int(df.YrSold.max()),
                  "max_living_area": float(df.GrLivArea.max()),
                  "policy": "Keep valid outliers; no target imputation; only selected inputs audited."})
    return df, audit


def make_preprocessor():
    """A new independent transformer for every model/fold, not a shared object."""
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         CATEGORICAL)])


def make_pipeline(model):
    return Pipeline([("prepare", make_preprocessor()), ("model", model)])


# 2. FEEDFORWARD ANN: EXPLICIT EARLY STOPPING AND REFIT ----------------------
class TabularANN(RegressorMixin, BaseEstimator):
    """PyTorch MLP with fold-safe preprocessing and fold-safe epoch selection.

    Loss: MSE on standardized log1p(price). Selection: validation RMSE in USD.
    Internal validation is ONLY for epochs, never the outer evaluation fold.
    After selecting an epoch, restart weights/preprocessing and fit all supplied
    fitting rows for that many epochs. This lets every procedure use all outer
    training rows for its final fit.
    """
    def __init__(self, hidden=(64, 32), dropout=0.10, learning_rate=0.001,
                 weight_decay=0.001, max_epochs=300, patience=30,
                 batch_size=64, validation_fraction=0.15, random_state=42):
        self.hidden = hidden
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def _network(self, n_inputs):
        torch.manual_seed(self.random_state)
        modules = []
        previous = n_inputs
        for width in self.hidden:
            modules.extend([nn.Linear(previous, width), nn.ReLU(), nn.Dropout(self.dropout)])
            previous = width
        modules.append(nn.Linear(previous, 1))  # linear output: continuous regression
        return nn.Sequential(*modules)

    def _train(self, x, y, xval=None, yval_usd=None, scaler=None, epochs=None):
        net = self._network(x.shape[1])
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.learning_rate,
                                       weight_decay=self.weight_decay)
        criterion = nn.MSELoss()
        xt = torch.as_tensor(x, dtype=torch.float32)
        yt = torch.as_tensor(y, dtype=torch.float32).reshape(-1, 1)
        xv = None if xval is None else torch.as_tensor(xval, dtype=torch.float32)
        generator = torch.Generator().manual_seed(self.random_state)
        best, best_epoch, stale = np.inf, 1, 0
        history = []
        for epoch in range(1, (epochs or self.max_epochs) + 1):
            net.train()
            perm = torch.randperm(len(xt), generator=generator)
            for start in range(0, len(xt), self.batch_size):
                ii = perm[start:start+self.batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(net(xt[ii]), yt[ii])
                if not torch.isfinite(loss): raise FloatingPointError("ANN loss is not finite")
                loss.backward()
                optimizer.step()
            net.eval()
            with torch.no_grad():
                train_out = net(xt).numpy().ravel()
                train_mse = float(np.mean((train_out-y)**2))
                if xv is not None:
                    val_out = net(xv).numpy().ravel()
                    val_z = scaler.transform(np.log1p(yval_usd).reshape(-1, 1)).ravel()
                    val_mse = float(np.mean((val_out-val_z)**2))
                    val_log = scaler.inverse_transform(val_out.reshape(-1, 1)).ravel()
                    val_pred = np.expm1(val_log)
                    val_rmse = metrics(yval_usd, val_pred)["RMSE"]
                    history.append({"epoch": epoch, "train_scaled_log_mse": train_mse,
                                    "validation_scaled_log_mse": val_mse,
                                    "validation_rmse_usd": val_rmse})
                    if val_rmse < best - 1.0:  # a one-dollar improvement resets patience
                        best, best_epoch, stale = val_rmse, epoch, 0
                    else:
                        stale += 1
                    if stale >= self.patience: break
                else:
                    history.append({"epoch": epoch, "train_scaled_log_mse": train_mse})
        return net, history, best_epoch

    def fit(self, X, y):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        X = X.copy()
        y = np.asarray(y, dtype=float)
        a, b = train_test_split(np.arange(len(X)), test_size=self.validation_fraction,
                               random_state=self.random_state)
        early_pre = make_preprocessor()
        xa = early_pre.fit_transform(X.iloc[a])
        xb = early_pre.transform(X.iloc[b])
        early_target = StandardScaler().fit(np.log1p(y[a]).reshape(-1, 1))
        ya = early_target.transform(np.log1p(y[a]).reshape(-1, 1)).ravel()
        _, self.history_, self.best_epoch_ = self._train(
            xa, ya, xb, y[b], early_target)
        self.early_fit_size_ = len(a)
        self.early_validation_size_ = len(b)
        self.preprocessor_ = make_preprocessor()
        xx = self.preprocessor_.fit_transform(X)
        self.target_scaler_ = StandardScaler().fit(np.log1p(y).reshape(-1, 1))
        yy = self.target_scaler_.transform(np.log1p(y).reshape(-1, 1)).ravel()
        self.network_, self.refit_history_, _ = self._train(xx, yy, epochs=self.best_epoch_)
        self.n_features_in_ = X.shape[1]
        self.encoded_features_ = xx.shape[1]
        self.parameter_count_ = sum(p.numel() for p in self.network_.parameters())
        return self

    def predict(self, X):
        xx = self.preprocessor_.transform(X)
        self.network_.eval()
        with torch.no_grad():
            z = self.network_(torch.as_tensor(xx, dtype=torch.float32)).numpy().ravel()
        log_price = self.target_scaler_.inverse_transform(z.reshape(-1, 1)).ravel()
        return np.expm1(log_price)  # no smearing correction; explicitly documented


# 3. SAME PROTOCOL FOR ALL MODEL PROCEDURES ---------------------------------
def make_procedures(inner_cv):
    """Grids frozen before outer results. n_jobs=1 for deterministic low-memory CPU use."""
    opts = dict(cv=inner_cv, scoring="neg_root_mean_squared_error", n_jobs=1,
                refit=True, return_train_score=True, error_score="raise")
    tree_grid = {"model__max_depth": [4, 6, 8, 10, None],
                 "model__min_samples_leaf": [1, 3, 5, 10]}
    knn_grid = {"model__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
                "model__weights": ["uniform", "distance"], "model__p": [1, 2]}
    ridge = TransformedTargetRegressor(regressor=make_pipeline(Ridge()))
    ridge_grid = [
        {"regressor__model__alpha": [0.1, 1., 10., 100., 1000.], "func": [None], "inverse_func": [None]},
        {"regressor__model__alpha": [0.1, 1., 10., 100., 1000.], "func": [np.log1p], "inverse_func": [np.expm1]}]
    return {
        "Mean baseline": make_pipeline(DummyRegressor(strategy="mean")),
        "Linear Regression": make_pipeline(LinearRegression()),
        "Decision Tree default": make_pipeline(DecisionTreeRegressor(random_state=SEED)),
        "Decision Tree tuned": GridSearchCV(make_pipeline(DecisionTreeRegressor(random_state=SEED)), tree_grid, **opts),
        "KNN default": make_pipeline(KNeighborsRegressor()),
        "KNN tuned": GridSearchCV(make_pipeline(KNeighborsRegressor()), knn_grid, **opts),
        "Ridge raw/log tuned": GridSearchCV(ridge, ridge_grid, **opts),
        "ANN log-price": GridSearchCV(TabularANN(random_state=SEED),
                                       {"hidden": [(32, 16), (64, 32)]}, **opts)}


def search_table(estimator):
    c = pd.DataFrame(estimator.cv_results_)
    result = pd.DataFrame({"parameters": c.params.map(lambda x: json.dumps(x, default=serializable)),
                           "mean_validation_RMSE": -c.mean_test_score,
                           "validation_fold_SD": c.std_test_score,
                           "mean_training_RMSE": -c.mean_train_score,
                           "rank": c.rank_test_score})
    return result.sort_values("rank")


def predictive_workflow(dev, holdout, result_dir):
    X, y = dev[FEATURES], dev.SalePrice.to_numpy()
    outer = KFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = {name: np.full(len(dev), np.nan) for name in MODEL_ORDER}
    fold_assignment = np.zeros(len(dev), dtype=int)
    bands = np.empty(len(dev), dtype=object)
    fold_rows, choices = [], []
    for fold, (fit, evaluate) in enumerate(outer.split(X), 1):
        print(f"\nOUTER FOLD {fold}/5 — fit={len(fit)}, evaluate={len(evaluate)}", flush=True)
        inner = KFold(n_splits=3, shuffle=True, random_state=SEED+fold)
        q1, q3 = np.quantile(y[fit], [.25, .75])
        bands[evaluate] = np.where(y[evaluate] < q1, "Lower", np.where(y[evaluate] > q3, "Higher", "Middle"))
        fold_assignment[evaluate] = fold
        for name, estimator in make_procedures(inner).items():
            started = time.perf_counter()
            estimator.fit(X.iloc[fit], y[fit])
            prediction = estimator.predict(X.iloc[evaluate])
            oof[name][evaluate] = prediction
            m = metrics(y[evaluate], prediction)
            train_metrics = metrics(y[fit], estimator.predict(X.iloc[fit]))
            fold_rows.append({"model": name, "outer_fold": fold, **m,
                              "training_RMSE": train_metrics["RMSE"]})
            choice = {"model": name, "outer_fold": fold}
            if isinstance(estimator, GridSearchCV):
                choice["parameters"] = estimator.best_params_
                choice["inner_RMSE"] = -estimator.best_score_
                fitted = estimator.best_estimator_
                search_table(estimator).to_csv(result_dir / f"search_fold{fold}_{name.split()[0].lower()}.csv", index=False)
            else: fitted = estimator
            if isinstance(fitted, TabularANN):
                choice["best_epoch"] = fitted.best_epoch_
                pd.DataFrame(fitted.history_).to_csv(result_dir / f"ann_history_fold{fold}.csv", index=False)
            choices.append(choice)
            print(f"  {name:25s} RMSE ${m['RMSE']:,.0f}  ({time.perf_counter()-started:.1f}s)", flush=True)
        pd.DataFrame(fold_rows).to_csv(result_dir / "outer_fold_metrics.csv", index=False)
    fold_df = pd.DataFrame(fold_rows)
    summary = []
    for name in MODEL_ORDER:
        if not np.isfinite(oof[name]).all(): raise AssertionError("Missing OOF prediction")
        part = fold_df[fold_df.model.eq(name)]
        summary.append({"model": name, "CV_mean_RMSE": part.RMSE.mean(),
                        "CV_SD_RMSE": part.RMSE.std(ddof=0),
                        **{f"OOF_{k}": v for k, v in metrics(y, oof[name]).items()}})
    comparison = pd.DataFrame(summary).sort_values("CV_mean_RMSE").reset_index(drop=True)
    winner = comparison.loc[comparison.model.ne("Mean baseline"), "model"].iloc[0]
    print(f"\nDevelopment-CV choice (locked before legacy evaluation): {winner}", flush=True)
    write_json(result_dir / "selection_locked.json", {"selected_model": winner,
               "criterion": "lowest outer mean RMSE; compare predefined model procedures",
               "legacy_holdout_used_for_selection": False})
    write_json(result_dir / "outer_fold_choices.json", choices)
    pred_frame = pd.DataFrame({"Id": dev.Id.to_numpy(), "actual": y,
                              "outer_fold": fold_assignment, "price_band": bands,
                              "Neighborhood": dev.Neighborhood.to_numpy()})
    for name in MODEL_ORDER: pred_frame[name] = oof[name]
    pred_frame.to_csv(result_dir / "oof_predictions.csv", index=False)
    # Final fitting procedures, still using only the original 1,168 development rows.
    final_inner = KFold(n_splits=3, shuffle=True, random_state=SEED+100)
    final_choices, legacy_rows, legacy_pred = {}, [], {"Id": holdout.Id.to_numpy(), "actual": holdout.SalePrice.to_numpy()}
    ann_final = None
    for name, estimator in make_procedures(final_inner).items():
        print(f"Final development-only fit: {name}", flush=True)
        estimator.fit(X, y)
        if isinstance(estimator, GridSearchCV):
            final_choices[name] = {"parameters": estimator.best_params_, "inner_RMSE": -estimator.best_score_}
            search_table(estimator).to_csv(result_dir / f"search_final_{name.split()[0].lower()}.csv", index=False)
            fitted = estimator.best_estimator_
        else:
            final_choices[name] = {"parameters": "fixed / no tuning"}
            fitted = estimator
        if isinstance(fitted, TabularANN):
            ann_final = fitted
            final_choices[name].update({"best_epoch": fitted.best_epoch_, "parameter_count": fitted.parameter_count_,
                                       "encoded_features": fitted.encoded_features_,
                                       "early_fit_n": fitted.early_fit_size_, "early_validation_n": fitted.early_validation_size_})
            pd.DataFrame(fitted.history_).to_csv(result_dir / "ann_history_final.csv", index=False)
            pd.DataFrame(fitted.refit_history_).to_csv(result_dir / "ann_refit_history_final.csv", index=False)
            torch.save(fitted.network_.state_dict(), result_dir / "ann_weights.pt")
        p = estimator.predict(holdout[FEATURES])
        legacy_rows.append({"model": name, **metrics(holdout.SalePrice, p)})
        legacy_pred[name] = p
    legacy_df = pd.DataFrame(legacy_rows)
    comparison = comparison.merge(legacy_df.rename(columns={"RMSE":"Legacy_RMSE", "MAE":"Legacy_MAE", "R2":"Legacy_R2"}), on="model")
    comparison.to_csv(result_dir / "final_comparison.csv", index=False)
    pd.DataFrame(legacy_pred).to_csv(result_dir / "legacy_holdout_predictions.csv", index=False)
    write_json(result_dir / "final_choices.json", final_choices)
    # Reproduce the exact midterm frozen configuration; it is not an additional selection candidate.
    frozen = make_pipeline(KNeighborsRegressor(n_neighbors=5, weights="distance", p=1)).fit(X, y)
    reproduction = metrics(holdout.SalePrice, frozen.predict(holdout[FEATURES]))
    write_json(result_dir / "midterm_reproduction.json", reproduction)
    # Model-selection error analysis: OOF predictions, no deletions or post-hoc refitting.
    errors = pred_frame[["Id", "actual", "outer_fold", "price_band", "Neighborhood"]].copy()
    errors["predicted"] = pred_frame[winner]
    errors["residual_pred_minus_actual"] = errors.predicted-errors.actual
    errors["absolute_error"] = errors.residual_pred_minus_actual.abs()
    errors["absolute_percentage_error"] = 100*errors.absolute_error/errors.actual
    errors.nlargest(10, "absolute_error").to_csv(result_dir / "largest_oof_errors.csv", index=False)
    by_band = errors.groupby("price_band", observed=True).agg(n=("Id","size"), MAE=("absolute_error","mean"),
                 mean_APE_percent=("absolute_percentage_error","mean"), median_APE_percent=("absolute_percentage_error","median"),
                 mean_residual=("residual_pred_minus_actual","mean")).reindex(["Lower","Middle","Higher"])
    by_band.to_csv(result_dir / "oof_price_band_errors.csv")
    by_area = errors.groupby("Neighborhood").agg(n=("Id","size"), MAE=("absolute_error","mean"),
                                                mean_residual=("residual_pred_minus_actual","mean"))
    by_area.to_csv(result_dir / "oof_neighborhood_errors.csv")
    return comparison, winner, errors, by_band, ann_final, reproduction, final_choices


# 4. EXPLORATORY CLUSTERING AND PCA, WITHOUT PRICE --------------------------
def cluster_and_pca(dev, result_dir):
    raw = dev[CLUSTER_FEATURES].copy()
    # Fixed transforms attenuate long area tails; no fitted statistics used here.
    raw[CLUSTER_LOG] = np.log1p(raw[CLUSTER_LOG])
    prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    z = prep.fit_transform(raw)
    rows, fits = [], {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(z)
        counts = np.bincount(km.labels_)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(z, km.labels_),
                     "smallest_cluster_n": counts.min(), "smallest_cluster_fraction": counts.min()/len(z)})
        fits[k] = km
    scores = pd.DataFrame(rows)
    eligible = scores[scores.smallest_cluster_fraction.ge(.05)]
    if eligible.empty: raise ValueError("No cluster solution meets the predefined 5% minimum-size rule")
    chosen_k = int(eligible.loc[eligible.silhouette.idxmax(), "k"])
    km = fits[chosen_k]
    stability = []
    for seed in range(SEED+1, SEED+6):
        other = KMeans(n_clusters=chosen_k, n_init=20, random_state=seed).fit_predict(z)
        stability.append({"seed": seed, "ARI_vs_seed42": adjusted_rand_score(km.labels_, other)})
    scores.to_csv(result_dir / "kmeans_selection.csv", index=False)
    pd.DataFrame(stability).to_csv(result_dir / "kmeans_seed_stability.csv", index=False)
    assigned = dev[["Id", "SalePrice"]+CLUSTER_FEATURES].copy()
    assigned["cluster"] = km.labels_+1
    profile = assigned.groupby("cluster").agg(n=("Id","size"), median_price=("SalePrice","median"),
        median_living_area=("GrLivArea","median"), median_lot_area=("LotArea","median"),
        median_basement=("TotalBsmtSF","median"), median_age=("HouseAge","median"),
        median_full_bath=("FullBath","median"), median_garage=("GarageCars","median"),
        median_fireplaces=("Fireplaces","median"), median_quality=("OverallQual","median"))
    profile.to_csv(result_dir / "cluster_profiles.csv")
    pca = PCA(svd_solver="full").fit(z)
    scores_pca = pca.transform(z)
    eig = pca.explained_variance_
    cum = np.cumsum(pca.explained_variance_ratio_)
    weights = pd.DataFrame(pca.components_.T, index=CLUSTER_FEATURES,
                           columns=[f"PC{i+1}" for i in range(len(CLUSTER_FEATURES))])
    # Exact sample correlation loadings (not confused with eigenvector weights).
    loadings = pd.DataFrame(np.corrcoef(z.T, scores_pca.T)[:z.shape[1], z.shape[1]:],
                            index=CLUSTER_FEATURES, columns=weights.columns)
    weights.to_csv(result_dir / "pca_component_weights.csv")
    loadings.to_csv(result_dir / "pca_correlation_loadings.csv")
    pd.DataFrame({"PC": np.arange(1,len(eig)+1), "eigenvalue": eig,
                  "explained_variance_ratio": pca.explained_variance_ratio_,
                  "cumulative_variance": cum}).to_csv(result_dir / "pca_variance.csv", index=False)
    assigned["PC1"], assigned["PC2"] = scores_pca[:,0], scores_pca[:,1]
    assigned.to_csv(result_dir / "cluster_assignments_pca.csv", index=False)
    result = {"k":chosen_k, "silhouette":float(scores.loc[scores.k.eq(chosen_k),"silhouette"].iloc[0]),
              "mean_initialization_ARI":float(np.mean([r["ARI_vs_seed42"] for r in stability])),
              "pc1_variance":float(pca.explained_variance_ratio_[0]),
              "pc2_variance":float(pca.explained_variance_ratio_[1]),
              "two_pc_variance":float(cum[1]), "components_for_90_percent":int(np.searchsorted(cum,.9)+1),
              "features":CLUSTER_FEATURES, "log_features":CLUSTER_LOG,
              "target_used_for_fitting_or_selection":False}
    write_json(result_dir / "unsupervised_summary.json",result)
    return scores, assigned, profile, pca, loadings, result


# 5. PLOTS: EACH FIGURE IS A SEPARATE CHART ----------------------------------
def save_figure(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder/name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_plots(dev, comparison, errors, by_band, ann, k_scores, assigned, profile, pca, loadings, folder):
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14,
                         "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12})
    dollar_k = FuncFormatter(lambda v, _: f"${v/1000:.0f}k")
    # Development-only EDA, retaining all observed rows.
    fig, ax = plt.subplots(figsize=(8,4.6)); ax.hist(dev.SalePrice,bins=30)
    ax.set(xlabel="Recorded sale price (USD)",ylabel="Houses",title="Price distribution · development data")
    ax.xaxis.set_major_formatter(dollar_k); save_figure(fig,folder,"01_price_distribution.png")
    fig,ax=plt.subplots(figsize=(8,4.6));ax.scatter(dev.GrLivArea,dev.SalePrice,s=15,alpha=.5)
    ax.set(xlabel="Above-ground living area (sq ft)",ylabel="Sale price (USD)",title="Area helps, but does not explain every price")
    ax.yaxis.set_major_formatter(dollar_k);save_figure(fig,folder,"02_area_price.png")
    cats=sorted(dev.GarageCars.dropna().unique());fig,ax=plt.subplots(figsize=(8,4.6))
    ax.boxplot([dev.loc[dev.GarageCars.eq(c),"SalePrice"] for c in cats],
               tick_labels=[f"{int(c)}\n(n={int(dev.GarageCars.eq(c).sum())})" for c in cats],showfliers=False)
    ax.set(xlabel="Garage capacity (cars)",ylabel="Sale price (USD)",title="Garage capacity · outlier markers hidden, rows retained")
    ax.yaxis.set_major_formatter(dollar_k);save_figure(fig,folder,"03_garage_price.png")
    top=dev.Neighborhood.value_counts().head(8).index
    groups=dev[dev.Neighborhood.isin(top)].groupby("Neighborhood").SalePrice.agg(["median","size"]).sort_values("median")
    fig,ax=plt.subplots(figsize=(8,4.6));ax.barh([f"{i} (n={int(r['size'])})" for i,r in groups.iterrows()],groups['median'])
    ax.set(xlabel="Median sale price (USD)",title="Eight most represented development neighborhoods")
    ax.xaxis.set_major_formatter(dollar_k);save_figure(fig,folder,"04_neighborhood_price.png")
    # Evaluation.
    show=comparison.sort_values("CV_mean_RMSE",ascending=False)
    fig,ax=plt.subplots(figsize=(9,5));ax.barh(show.model,show.CV_mean_RMSE,xerr=show.CV_SD_RMSE,capsize=3)
    ax.set(xlabel="Outer-fold RMSE (USD): mean ± fold SD",title="Same outer folds · inner tuning only")
    ax.xaxis.set_major_formatter(dollar_k);save_figure(fig,folder,"05_model_comparison.png")
    fig,ax=plt.subplots(figsize=(7,5));ax.scatter(errors.actual,errors.predicted,s=15,alpha=.5)
    lo=min(errors.actual.min(),errors.predicted.min());hi=max(errors.actual.max(),errors.predicted.max())
    ax.plot([lo,hi],[lo,hi],linestyle="--",label="Perfect prediction")
    for _, row in errors.nlargest(2, "absolute_error").iterrows():
        ax.annotate(f"Id {int(row.Id)}", (row.actual, row.predicted), xytext=(7, 4), textcoords="offset points", fontsize=11)
    ax.set(xlabel="Actual price (USD)",ylabel="Out-of-fold prediction (USD)",title="Selected procedure · genuine out-of-fold predictions")
    ax.xaxis.set_major_formatter(dollar_k);ax.yaxis.set_major_formatter(dollar_k);ax.legend()
    save_figure(fig,folder,"06_oof_actual_predicted.png")
    fig,ax=plt.subplots(figsize=(8,4.6));ax.scatter(errors.predicted,errors.residual_pred_minus_actual,s=15,alpha=.5)
    ax.axhline(0,linestyle="--");ax.set(xlabel="Out-of-fold predicted price (USD)",ylabel="Predicted − actual (USD)",title="Residuals reveal remaining large errors")
    ax.xaxis.set_major_formatter(dollar_k);ax.yaxis.set_major_formatter(dollar_k);save_figure(fig,folder,"07_oof_residuals.png")
    fig,ax=plt.subplots(figsize=(7,4.6));ax.bar(by_band.index,by_band.MAE)
    for i,(_,r) in enumerate(by_band.iterrows()):ax.annotate(f"${r.MAE:,.0f}\nn={int(r.n)}",(i,r.MAE),ha="center",xytext=(0,5),textcoords="offset points",fontsize=11)
    ax.set_ylim(0,by_band.MAE.max()*1.27);ax.set(ylabel="MAE (USD)",xlabel="Actual-price band; thresholds from each outer training fold",title="OOF dollar error by price band")
    ax.yaxis.set_major_formatter(dollar_k);save_figure(fig,folder,"08_error_bands.png")
    fig,ax=plt.subplots(figsize=(7,4.4));ax.plot(k_scores.k,k_scores.silhouette,marker="o")
    ax.set(xticks=k_scores.k,xlabel="Number of clusters k",ylabel="Mean silhouette",title="K-Means selection · highest eligible silhouette")
    save_figure(fig,folder,"09_kmeans_silhouette.png")
    fig,ax=plt.subplots(figsize=(7,4.4));ax.plot(k_scores.k,k_scores.inertia,marker="o")
    ax.set(xticks=k_scores.k,xlabel="Number of clusters k",ylabel="Within-cluster sum of squares",title="Inertia falls with k; it cannot choose k alone")
    save_figure(fig,folder,"10_kmeans_inertia.png")
    fig,ax=plt.subplots(figsize=(8,5))
    for cluster, g in assigned.groupby("cluster"):
        ax.scatter(g.PC1,g.PC2,s=15,alpha=.55,label=f"Cluster {cluster} (n={len(g)})")
    ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})",title="PCA projection of clusters fitted in all 8 dimensions")
    ax.legend(fontsize=12);save_figure(fig,folder,"11_pca_clusters.png")
    fig,ax=plt.subplots(figsize=(7,4.4));xx=np.arange(1,len(pca.components_)+1)
    ax.bar(xx,pca.explained_variance_ratio_*100,label="Individual")
    ax.plot(xx,np.cumsum(pca.explained_variance_ratio_)*100,marker="o",label="Cumulative")
    ax.axhline(90,linestyle="--",label="90% reference")
    ax.set(xticks=xx,ylim=(0,105),xlabel="Principal component",ylabel="Explained feature variance (%)",title="PCA explains feature variation, not prediction accuracy")
    ax.legend();save_figure(fig,folder,"12_pca_variance.png")
    hist=pd.DataFrame(ann.history_);fig,ax=plt.subplots(figsize=(8,4.8))
    ax.plot(hist.epoch,hist.train_scaled_log_mse,label="Internal training")
    ax.plot(hist.epoch,hist.validation_scaled_log_mse,label="Internal validation")
    ax.axvline(ann.best_epoch_,linestyle="--",label=f"Selected epoch {ann.best_epoch_}")
    ax.set(xlabel="Epoch",ylabel="MSE on standardized log1p(price)",title="ANN epoch-selection run · not the legacy holdout")
    ax.legend();save_figure(fig,folder,"13_ann_loss.png")
    fig,ax=plt.subplots(figsize=(8,4.5));ax.plot(hist.epoch,hist.validation_rmse_usd)
    ax.axvline(ann.best_epoch_,linestyle="--",label=f"Selected epoch {ann.best_epoch_}")
    ax.set(xlabel="Epoch",ylabel="Internal validation RMSE (USD)",title="Early stopping follows the project metric")
    ax.yaxis.set_major_formatter(dollar_k);ax.legend();save_figure(fig,folder,"14_ann_validation_rmse.png")


# 6. ENTRY POINT AND REPRODUCIBILITY MANIFEST -------------------------------
def run(data_path: Path, output_dir: Path):
    started=time.perf_counter()
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    output_dir.mkdir(parents=True,exist_ok=True)
    result_dir=output_dir/"results";result_dir.mkdir(exist_ok=True)
    plot_dir=output_dir/"plots";plot_dir.mkdir(exist_ok=True)
    df,audit=load_data(data_path)
    # Row-wise checks and transformations precede the split. Fitted preprocessing stays within each training fold.
    dev,holdout=train_test_split(df,test_size=.20,random_state=SEED)
    audit.update({"development_rows":len(dev),"legacy_holdout_rows":len(holdout),
                  "development_missing_frontage":int(dev.LotFrontage.isna().sum()),
                  "development_price_mean":float(dev.SalePrice.mean()),
                  "development_price_median":float(dev.SalePrice.median()),
                  "development_price_skewness":float(dev.SalePrice.skew()),
                  "development_area_price_correlation":float(dev.GrLivArea.corr(dev.SalePrice))})
    write_json(result_dir/"data_audit.json",audit)
    pd.DataFrame({"Id":df.Id,"partition":np.where(df.Id.isin(dev.Id),"development","legacy_holdout")}).to_csv(result_dir/"split_manifest.csv",index=False)
    print(json.dumps(audit,indent=2),flush=True)
    # All procedures share the same outer folds. The previously inspected holdout is a secondary benchmark.
    with threadpool_limits(limits=1):
        comparison,winner,errors,by_band,ann,reproduction,choices=predictive_workflow(dev,holdout,result_dir)
        # Fit K-Means and PCA on development features for exploration. They never feed the predictors.
        k_scores,assigned,profile,pca,loadings,unsup=cluster_and_pca(dev,result_dir)
        make_plots(dev,comparison,errors,by_band,ann,k_scores,assigned,profile,pca,loadings,plot_dir)
    base=comparison[comparison.model.eq("Mean baseline")].iloc[0]
    win=comparison[comparison.model.eq(winner)].iloc[0]
    summary={"selected_model":winner,"same_inputs":FEATURES,"n_selected_inputs":len(FEATURES),
             "encoded_inputs_full_development":ann.encoded_features_,
             "winner_CV_mean_RMSE":float(win.CV_mean_RMSE),"winner_OOF_RMSE":float(win.OOF_RMSE),
             "winner_OOF_MAE":float(win.OOF_MAE),"winner_OOF_R2":float(win.OOF_R2),
             "winner_legacy_RMSE":float(win.Legacy_RMSE),
             "CV_RMSE_reduction_vs_baseline_percent":float(100*(1-win.CV_mean_RMSE/base.CV_mean_RMSE)),
             "legacy_RMSE_reduction_vs_baseline_percent":float(100*(1-win.Legacy_RMSE/base.Legacy_RMSE)),
             "midterm_frozen_knn_legacy":reproduction,"unsupervised":unsup,"final_model_choices":choices,
             "caution":"Nested CV evaluates predefined procedures on already studied development data. "
                        "Selecting the best family on these results adds selection optimism. The reused "
                        "midterm holdout is secondary, not a new independent final test."}
    write_json(result_dir/"summary.json",summary)
    versions={name:importlib.metadata.version(name) for name in ["numpy","pandas","matplotlib","scikit-learn","torch","scipy","threadpoolctl"]}
    manifest={"python":platform.python_version(),"platform":platform.platform(),"packages":versions,
              "seed":SEED,"outer_folds":5,"inner_folds":3,"sources":SOURCES,
              "data_sha256":audit["sha256_csv"],"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "elapsed_seconds":time.perf_counter()-started,"synthetic_data":False,
              "cpu_threads":1,"model_search_configs":{"tree":20,"knn":28,"ridge":10,"ann":2},
              "execution_order":["audit and row-wise features","original 80/20 split","nested CV and selection lock",
                                  "development-only final fits","secondary legacy evaluation","development-only K-Means/PCA","plots"]}
    write_json(result_dir/"run_manifest.json",manifest)
    print("\nFINAL COMPARISON (USD)\n"+comparison.round(3).to_string(index=False),flush=True)
    print("\nUNSUPERVISED\n"+json.dumps(unsup,indent=2),flush=True)
    print(f"\nCompleted. Results: {result_dir.resolve()}\nPlots: {plot_dir.resolve()}",flush=True)
    return summary


def main():
    here=Path(__file__).resolve().parent
    default_data=here/"train.csv"
    if not default_data.exists(): default_data=here/"data"/"train.csv"
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data",type=Path,default=default_data,help="Original train.csv or competition ZIP")
    parser.add_argument("--output",type=Path,default=here/"final_outputs",help="Output folder; existing generated files are overwritten")
    args=parser.parse_args()
    run(args.data,args.output)


if __name__=="__main__":
    main()
