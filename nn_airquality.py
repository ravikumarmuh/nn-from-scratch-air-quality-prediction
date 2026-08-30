"""
Predicting Air Quality with Neural Networks -- built from First Principles
=============================================================================

Pipeline
--------
1. Data     : synthetic_air_quality.py -- see that file's docstring for why,
              and how to swap in the real Kaggle/GFG city_day.csv.
2. EDA      : AQI trend over time, distribution by city, pollutant correlations.
3. Model    : a from-scratch NumPy feedforward regressor --
                  12 pollutant features -> Dense(64,ReLU) -> Dense(32,ReLU) -> Dense(1)
              trained by manually-derived backpropagation with mean-squared-error
              loss (mirrors the original tutorial's TensorFlow architecture exactly,
              just implemented without a framework).
4. Baselines: Linear Regression, Random Forest, and scikit-learn's own MLPRegressor
              (architecture-matched sanity check, as in the earlier projects).
5. Structure : because the target here is a REAL documented nonlinear function
   recovery   (max of piecewise-linear CPCB sub-indices, not a black box), we can
              directly check whether the trained network recovers pieces of that
              structure -- something not possible with a real, unknown target.
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from synthetic_air_quality import generate_dataset, AQI_POLLUTANTS, sub_index, true_aqi, BREAKPOINTS

RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)
OUT = "/home/claude/airquality_project"

FEATURE_COLUMNS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3",
                    "Benzene", "Toluene", "Xylene"]

# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
data = generate_dataset(n_days=300, seed=RNG_SEED)
print(f"Dataset: {data.shape[0]} rows across {data['City'].nunique()} cities")
print(data[FEATURE_COLUMNS + ["AQI"]].describe().T[["mean", "std", "min", "max"]])

# ---------------------------------------------------------------------------
# 2. EDA figures
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4.5))
for city in ["Delhi", "Mumbai", "Bengaluru", "Patna"]:
    sub = data[data["City"] == city]
    ax.plot(sub["Date"], sub["AQI"], label=city, linewidth=1)
ax.set_title("AQI trend over time (selected cities)")
ax.set_ylabel("AQI"); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_aqi_trend.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.5))
order = data.groupby("City")["AQI"].median().sort_values(ascending=False).index
grouped = [data.loc[data["City"] == city, "AQI"].values for city in order]
ax.boxplot(grouped, tick_labels=list(order))
ax.set_xticklabels(order, rotation=30, ha="right")
ax.set_title("AQI distribution by city"); ax.set_ylabel("AQI")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_aqi_by_city.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 6.5))
corr = data[FEATURE_COLUMNS + ["AQI"]].corr()
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=8)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
fig.colorbar(im, fraction=0.046)
ax.set_title("Pollutant / AQI correlation matrix")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_correlation.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 3. Train/val/test split and standardisation
# ---------------------------------------------------------------------------
X = data[FEATURE_COLUMNS].values
y = data["AQI"].values

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=RNG_SEED)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=RNG_SEED)

scaler = StandardScaler().fit(X_train)
X_train_s, X_val_s, X_test_s = scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
y_train_s = y_scaler.transform(y_train.reshape(-1, 1)).ravel()
y_val_s = y_scaler.transform(y_val.reshape(-1, 1)).ravel()
# test target is kept in original AQI units for reporting; scaled version used only for training checks

print(f"\nTrain: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")


# ---------------------------------------------------------------------------
# 4. From-scratch feedforward regressor (mirrors the tutorial's 64-32-1 architecture)
# ---------------------------------------------------------------------------
class MLPRegressorScratch:
    """
    x -> Linear(W1,b1)+ReLU -> Linear(W2,b2)+ReLU -> Linear(W3,b3) -> yhat

    Loss: mean squared error + L2 weight decay.
    Backprop derived by hand for all three layers.
    """

    def __init__(self, n_in, h1, h2, seed=0):
        g = np.random.default_rng(seed)
        self.W1 = g.normal(0, np.sqrt(2.0 / n_in), size=(n_in, h1)); self.b1 = np.zeros(h1)
        self.W2 = g.normal(0, np.sqrt(2.0 / h1), size=(h1, h2));     self.b2 = np.zeros(h2)
        self.W3 = g.normal(0, np.sqrt(2.0 / h2), size=(h2, 1));      self.b3 = np.zeros(1)
        for name in ["W1", "b1", "W2", "b2", "W3", "b3"]:
            setattr(self, "v" + name, np.zeros_like(getattr(self, name)))

    def forward(self, X):
        z1 = X @ self.W1 + self.b1; a1 = np.maximum(0, z1)
        z2 = a1 @ self.W2 + self.b2; a2 = np.maximum(0, z2)
        z3 = a2 @ self.W3 + self.b3
        return z3.ravel(), (X, z1, a1, z2, a2, z3)

    def loss(self, yhat, y, l2):
        m = y.shape[0]
        data_loss = np.mean((yhat - y) ** 2)
        reg = (l2 / (2 * m)) * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2) + np.sum(self.W3 ** 2))
        return data_loss + reg

    def backward(self, cache, y, l2):
        X, z1, a1, z2, a2, z3 = cache
        m = y.shape[0]
        dz3 = 2 * (z3.ravel() - y).reshape(-1, 1) / m
        dW3 = a2.T @ dz3 + (l2 / m) * self.W3
        db3 = dz3.sum(axis=0)

        da2 = dz3 @ self.W3.T
        dz2 = da2 * (z2 > 0)
        dW2 = a1.T @ dz2 + (l2 / m) * self.W2
        db2 = dz2.sum(axis=0)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0)
        dW1 = X.T @ dz1 + (l2 / m) * self.W1
        db1 = dz1.sum(axis=0)

        return dW1, db1, dW2, db2, dW3, db3

    def step(self, grads, lr, momentum):
        names = ["W1", "b1", "W2", "b2", "W3", "b3"]
        for name, g in zip(names, grads):
            v = getattr(self, "v" + name)
            v[:] = momentum * v - lr * g
            setattr(self, name, getattr(self, name) + v)

    def predict(self, X):
        yhat, _ = self.forward(X)
        return yhat


def train(net, Xtr, ytr, Xval, yval, epochs=300, batch_size=32, lr=0.05, l2=1e-4,
          momentum=0.9, lr_decay=0.995, patience=25):
    n = Xtr.shape[0]
    history = {"train_loss": [], "val_loss": []}
    cur_lr = lr
    best_val, best_state, best_epoch, since_improve = np.inf, None, 0, 0

    for epoch in range(epochs):
        perm = rng.permutation(n)
        Xs, ys = Xtr[perm], ytr[perm]
        for start in range(0, n, batch_size):
            xb, yb = Xs[start:start + batch_size], ys[start:start + batch_size]
            yhat, cache = net.forward(xb)
            grads = net.backward(cache, yb, l2)
            net.step(grads, cur_lr, momentum)
        cur_lr *= lr_decay

        tr_pred, _ = net.forward(Xtr); val_pred, _ = net.forward(Xval)
        tr_loss = net.loss(tr_pred, ytr, l2); val_loss = net.loss(val_pred, yval, l2)
        history["train_loss"].append(tr_loss); history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val, best_epoch = val_loss, epoch
            best_state = {k: getattr(net, k).copy() for k in ["W1", "b1", "W2", "b2", "W3", "b3"]}
            since_improve = 0
        else:
            since_improve += 1
            if since_improve >= patience:
                break

    for k, v in best_state.items():
        setattr(net, k, v)
    history["best_epoch"], history["stopped_epoch"] = best_epoch, epoch
    return history


net = MLPRegressorScratch(n_in=len(FEATURE_COLUMNS), h1=64, h2=32, seed=RNG_SEED)
history = train(net, X_train_s, y_train_s, X_val_s, y_val_s,
                 epochs=300, batch_size=32, lr=0.05, l2=1e-4, momentum=0.9,
                 lr_decay=0.995, patience=25)
print(f"Early stopping: restored checkpoint from epoch {history['best_epoch']} "
      f"(stopped at epoch {history['stopped_epoch']})")

test_pred_s = net.predict(X_test_s)
test_pred = y_scaler.inverse_transform(test_pred_s.reshape(-1, 1)).ravel()

mse_scratch = mean_squared_error(y_test, test_pred)
rmse_scratch = np.sqrt(mse_scratch)
mae_scratch = mean_absolute_error(y_test, test_pred)
r2_scratch = r2_score(y_test, test_pred)
print(f"\n=== From-scratch NN (test set) ===\nMSE={mse_scratch:.2f}  RMSE={rmse_scratch:.2f}  "
      f"MAE={mae_scratch:.2f}  R2={r2_scratch:.4f}")

# Learning curves
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(history["train_loss"], label="train")
ax.plot(history["val_loss"], label="val")
ax.axvline(history["best_epoch"], color="gray", linestyle="--", linewidth=1,
            label=f"restored checkpoint (epoch {history['best_epoch']})")
ax.set_title("Loss (MSE on standardised AQI, + L2)")
ax.set_xlabel("epoch"); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_learning_curve.png", dpi=150)
plt.close(fig)

# Predicted vs actual, and residuals
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].scatter(y_test, test_pred, s=10, alpha=0.4)
lims = [0, max(y_test.max(), test_pred.max()) * 1.05]
axes[0].plot(lims, lims, "k--", linewidth=1)
axes[0].set_xlabel("True AQI"); axes[0].set_ylabel("Predicted AQI")
axes[0].set_title(f"Predicted vs. true AQI (test), $R^2$={r2_scratch:.3f}")

residuals = test_pred - y_test
axes[1].scatter(y_test, residuals, s=10, alpha=0.4)
axes[1].axhline(0, color="k", linestyle="--", linewidth=1)
axes[1].set_xlabel("True AQI"); axes[1].set_ylabel("Residual (predicted - true)")
axes[1].set_title("Residuals vs. true AQI")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_pred_vs_actual.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 5. Baselines
# ---------------------------------------------------------------------------
results = {}

linreg = LinearRegression().fit(X_train_s, y_train)
results["Linear Regression"] = linreg.predict(X_test_s)

rf = RandomForestRegressor(n_estimators=300, max_depth=None, random_state=RNG_SEED, n_jobs=-1)
rf.fit(X_train_s, y_train)
results["Random Forest"] = rf.predict(X_test_s)

sk_mlp = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", solver="sgd",
                       momentum=0.9, learning_rate_init=0.05, alpha=1e-4,
                       max_iter=300, random_state=RNG_SEED)
sk_mlp.fit(X_train_s, y_train_s)
results["scikit-learn MLP (same architecture)"] = y_scaler.inverse_transform(
    sk_mlp.predict(X_test_s).reshape(-1, 1)).ravel()

results["From-scratch NN (this work)"] = test_pred

metrics_table = {}
for name, pred in results.items():
    metrics_table[name] = {
        "MSE": mean_squared_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "MAE": mean_absolute_error(y_test, pred),
        "R2": r2_score(y_test, pred),
    }

print("\n=== Test-set metrics comparison ===")
for name, m in metrics_table.items():
    print(f"{name:38s} RMSE={m['RMSE']:7.2f}  MAE={m['MAE']:7.2f}  R2={m['R2']:.4f}")

# Bar chart of R^2
fig, ax = plt.subplots(figsize=(7.5, 4))
names = list(metrics_table.keys())
r2s = [metrics_table[n]["R2"] for n in names]
bars = ax.bar(range(len(names)), r2s, color=["#888"] * (len(names) - 1) + ["#2b6cb0"])
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
ax.set_ylabel("$R^2$ (test set)"); ax.set_ylim(0, 1.02)
for b, v in zip(bars, r2s):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
ax.set_title("Test $R^2$: from-scratch NN vs. baselines")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_comparison.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 6. Structure recovery: does the network reconstruct the true CPCB sub-index shape?
# ---------------------------------------------------------------------------
# Sweep PM2.5 (holding all other features at their training-set medians) and
# compare the network's predicted AQI response against the true CPCB PM2.5
# sub-index curve (recalling AQI = max of sub-indices, so for a PM2.5-dominated
# regime the response should track the PM2.5 breakpoint kinks).
medians = np.median(X_train, axis=0)
pm25_idx = FEATURE_COLUMNS.index("PM2.5")
pm25_range = np.linspace(5, 300, 200)
sweep = np.tile(medians, (len(pm25_range), 1))
sweep[:, pm25_idx] = pm25_range
sweep_s = scaler.transform(sweep)
sweep_pred_s = net.predict(sweep_s)
sweep_pred = y_scaler.inverse_transform(sweep_pred_s.reshape(-1, 1)).ravel()
true_subidx_pm25 = sub_index("PM2.5", pm25_range)

fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.plot(pm25_range, sweep_pred, label="Network prediction (other features at median)", linewidth=2)
ax.plot(pm25_range, true_subidx_pm25, label="True CPCB PM2.5 sub-index", linestyle="--", linewidth=2)
for bp_lo, bp_hi, i_lo, i_hi in BREAKPOINTS["PM2.5"]:
    ax.axvline(bp_hi, color="gray", linewidth=0.5, alpha=0.5)
ax.set_xlabel("PM2.5 (\u00b5g/m\u00b3)"); ax.set_ylabel("AQI")
ax.set_title("Structure recovery: predicted AQI vs. PM2.5, other pollutants held at median")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_structure_recovery.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 7. Sample "user input" prediction (mirrors the original tutorial's final step)
# ---------------------------------------------------------------------------
user_input = pd.DataFrame([{
    "PM2.5": 81, "PM10": 124, "NO": 1.44, "NO2": 20, "NOx": 12, "NH3": 10,
    "CO": 0.1, "SO2": 15, "O3": 127, "Benzene": 0.20, "Toluene": 6, "Xylene": 0.06,
}])[FEATURE_COLUMNS]
user_scaled = scaler.transform(user_input.values)
user_pred_s = net.predict(user_scaled)
user_pred = y_scaler.inverse_transform(user_pred_s.reshape(-1, 1)).ravel()[0]
true_user_aqi, true_user_dominant = true_aqi(user_input.assign(**{
    c: user_input[c] for c in AQI_POLLUTANTS if c in user_input.columns
}))
print(f"\nSample prediction -- predicted AQI: {user_pred:.1f} "
      f"(true CPCB formula AQI for these values: {true_user_aqi[0]:.1f}, "
      f"driven by {true_user_dominant[0]})")

# ---------------------------------------------------------------------------
# 8. Save results
# ---------------------------------------------------------------------------
with open(f"{OUT}/results.json", "w") as f:
    json.dump({
        "n_train": len(X_train), "n_val": len(X_val), "n_test": len(X_test),
        "best_epoch": int(history["best_epoch"]), "stopped_epoch": int(history["stopped_epoch"]),
        "scratch_metrics": {"MSE": mse_scratch, "RMSE": rmse_scratch, "MAE": mae_scratch, "R2": r2_scratch},
        "all_metrics": {k: {m: float(v) for m, v in vals.items()} for k, vals in metrics_table.items()},
        "sample_prediction": {"predicted_aqi": float(user_pred),
                               "true_formula_aqi": float(true_user_aqi[0]),
                               "true_dominant_pollutant": str(true_user_dominant[0])},
    }, f, indent=2)

print("\nAll figures and results.json written to", OUT)
