"""Compare post-processing models on the PPNN feather data.

Fit on 2007-2014, score on 2015 (validation). Lower CRPS is better.
Run:  python compare_models.py
"""
import time
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

DATA_PATH = "data_RL18.feather"
EVAL_YEAR = 2015   # keep 2016 for your final model only


def crps(mu, sigma, y):
    z = (y - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def load_data(path):
    data = pd.read_feather(path).drop(columns=["sm_mean", "sm_var"])
    year = pd.to_datetime(data.iloc[:, 0]).dt.year.to_numpy()
    obs = data.iloc[:, 2].to_numpy(float)
    keep = np.isfinite(obs)
    return data[keep].reset_index(drop=True), year[keep], obs[keep]


def run_neural_net(X, station, obs, tr, ev, runs):
    import tensorflow as tf
    from tensorflow.keras import layers, Model, optimizers

    def loss(y_true, y_pred):
        y = tf.reshape(tf.cast(y_true, y_pred.dtype), [-1])
        mu, s = y_pred[:, 0], tf.abs(y_pred[:, 1]) + 1e-6
        z = (y - mu) / s
        cdf = 0.5 * (1 + tf.math.erf(z / np.sqrt(2)))
        pdf = tf.exp(-z ** 2 / 2) / np.sqrt(2 * np.pi)
        return tf.reduce_mean(s * (z * (2 * cdf - 1) + 2 * pdf - 1 / np.sqrt(np.pi)))

    scale = np.abs(X[tr]).max(axis=0)
    scale[scale == 0] = 1
    Xs = (X / scale).astype("float32")
    scores = []
    for _ in range(runs):
        x_in, id_in = layers.Input((X.shape[1],)), layers.Input((1,))
        emb = layers.Flatten()(layers.Embedding(int(station.max()) + 1, 2)(id_in))
        h = layers.Dense(512, activation="relu")(layers.Concatenate()([x_in, emb]))
        model = Model([x_in, id_in], layers.Dense(2)(h))
        model.compile(optimizer=optimizers.Adam(0.002), loss=loss)
        model.fit([Xs[tr], station[tr]], obs[tr], epochs=15, batch_size=4096, verbose=0)
        p = model.predict([Xs[ev], station[ev]], batch_size=4096, verbose=0)
        scores.append(crps(p[:, 0], np.abs(p[:, 1]) + 1e-6, obs[ev]).mean())
    return np.mean(scores)


def compare_models(path=DATA_PATH, eval_year=EVAL_YEAR, nn_runs=3, rf_rows=200_000):
    data, year, obs = load_data(path)
    ens_mean = data["t2m_mean"].to_numpy(float)
    ens_std = np.sqrt(data["t2m_var"].to_numpy(float)).clip(0.05)
    corr = obs - ens_mean                      # what the models learn to predict
    station = pd.to_numeric(data["station"]).to_numpy(int)
    X = data.iloc[:, 3:42].to_numpy(float)

    train = year < eval_year
    ev = year == eval_year
    fit_mean = year < eval_year - 1            # learns mu
    fit_sigma = year == eval_year - 1          # learns the size of the errors

    # station information for the non-neural models: average past error
    bias = pd.Series(corr[fit_mean]).groupby(station[fit_mean]).mean()
    st_bias = pd.Series(station).map(bias).fillna(0).to_numpy()
    X_st = np.column_stack([X, st_bias])

    results = []

    def record(name, score, start):
        results.append((name, score, time.time() - start))
        print(f"{name:20s} CRPS {score:.3f}  ({results[-1][2]:.0f} s)")

    # 1. raw ensemble
    t = time.time()
    record("Raw ensemble", crps(ens_mean[ev], ens_std[ev], obs[ev]).mean(), t)

    # 2. global EMOS
    t = time.time()
    def emos(p, m):
        mu = p[0] + p[1] * ens_mean[m]
        sigma = np.exp(p[2] + p[3] * np.log(ens_std[m]))
        return mu, sigma
    best = minimize(lambda p: crps(*emos(p, train), obs[train]).mean(),
                    [0.0, 1.0, 0.0, 0.5], method="Nelder-Mead",
                    options={"maxiter": 800})
    record("EMOS (global)", crps(*emos(best.x, ev), obs[ev]).mean(), t)

    # 3. regression models: one model for mu, a second for sigma
    rng = np.random.default_rng(42)
    idx = np.flatnonzero(fit_mean)
    rf_idx = rng.choice(idx, min(rf_rows, len(idx)), replace=False)
    models = {
        "Linear regression": (LinearRegression(), idx),
        "Random forest": (RandomForestRegressor(
            n_estimators=100, min_samples_leaf=20, max_features=0.33,
            n_jobs=-1, random_state=42), rf_idx),
        "Gradient boosting": (HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, random_state=42), idx),
    }
    try:
        from lightgbm import LGBMRegressor
        models["LightGBM"] = (LGBMRegressor(
            n_estimators=1000, learning_rate=0.03, num_leaves=63,
            random_state=42, verbose=-1), idx)
    except ImportError:
        print("LightGBM not installed, skipping (pip install lightgbm)")

    for name, (model, rows) in models.items():
        t = time.time()
        model.fit(X_st[rows], corr[rows])
        abs_err = np.abs(corr[fit_sigma] - model.predict(X_st[fit_sigma]))
        spread = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                               random_state=42)
        spread.fit(X_st[fit_sigma], abs_err)
        mu = ens_mean[ev] + model.predict(X_st[ev])
        sigma = (spread.predict(X_st[ev]) * np.sqrt(np.pi / 2)).clip(0.1)
        record(name, crps(mu, sigma, obs[ev]).mean(), t)

    # 4. neural network (same design as nn_aux_emb)
    try:
        t = time.time()
        record("Neural network", run_neural_net(X, station, obs, train, ev, nn_runs), t)
    except ImportError:
        print("TensorFlow not installed, skipping the neural network")

    table = pd.DataFrame(results, columns=["model", "CRPS", "seconds"])
    return table.sort_values("CRPS").reset_index(drop=True)


if __name__ == "__main__":
    table = compare_models()
    print(table.round(3).to_string(index=False))
    # table.to_csv("model_comparison.csv", index=False)