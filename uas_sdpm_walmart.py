# %% [markdown]
# # UAS 21S4104 SDPM - Prediksi Weekly Sales Walmart (Store-Week)
# Jalur Manufaktur/Tangible | Regresi time-series | Split kronologis 70/15/15
# Model: Ridge, MLP, LSTM, GRU. Model dipilih berdasarkan **validation**, test hanya untuk pelaporan.

# %% 1. Setup
import os, json, time, random, hashlib, urllib.request
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, joblib, sklearn, matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED, WINDOW, EPOCHS, PATIENCE = 42, 4, 60, 8
tf.config.experimental.enable_op_determinism()
# Root proyek: berjalan dari root, notebooks/, src/, atau Colab
ROOT = ".." if os.path.basename(os.getcwd()) in ("notebooks", "src") else "."
P = lambda *a: os.path.join(ROOT, *a)
for d in ("data", "models", "experiments", "outputs"):
    os.makedirs(P(d), exist_ok=True)

# %% 2. Data asli (tanpa fallback sintetis)
# Sumber: Kaggle yasserh/walmart-dataset. URL di bawah adalah salinan publik di GitHub.
URL = "https://raw.githubusercontent.com/Kash1r/Walmart-Sales-Data-Analysis/main/Walmart.csv"
if not os.path.exists(P("data", "Walmart.csv")):
    urllib.request.urlretrieve(URL, P("data", "Walmart.csv"))
raw = pd.read_csv(P("data", "Walmart.csv"))
DATA_SHA = hashlib.sha256(open(P("data", "Walmart.csv"), "rb").read().replace(b"\r", b"")).hexdigest()
assert raw.shape == (6435, 8) and raw.Store.nunique() == 45, "Dataset tidak sesuai"
quality = {"baris": len(raw), "kolom": raw.shape[1], "store": int(raw.Store.nunique()),
           "minggu": int(raw.Date.nunique()), "missing": int(raw.isna().sum().sum()),
           "duplikat": int(raw.duplicated().sum()), "sha256": DATA_SHA}
print(quality); print(raw.head()); print(raw.describe().T)

# %% 3. Feature engineering (semua lag memakai shift >= 1) dan split kronologis
def engineer_features(df):
    d = df.copy()
    d["Date"] = pd.to_datetime(d["Date"], format="%d-%m-%Y")
    d = d.sort_values(["Store", "Date"]).reset_index(drop=True)
    d["Month_Sin"] = np.sin(2 * np.pi * d.Date.dt.month / 12)
    d["Month_Cos"] = np.cos(2 * np.pi * d.Date.dt.month / 12)
    g = d.groupby("Store")["Weekly_Sales"]
    for k in (1, 2, 4):
        d[f"Lag_{k}"] = g.shift(k)
    d["Rolling_Mean_4"] = g.transform(lambda s: s.shift(1).rolling(4).mean())
    d["Rolling_Std_4"] = g.transform(lambda s: s.shift(1).rolling(4).std())
    return d.dropna().reset_index(drop=True)

BASE = ["Store", "Holiday_Flag", "Temperature", "Fuel_Price", "CPI", "Unemployment", "Month_Sin", "Month_Cos"]
FULL = BASE + ["Lag_1", "Lag_2", "Lag_4", "Rolling_Mean_4", "Rolling_Std_4"]
df = engineer_features(raw)
dates = np.sort(df.Date.unique())
i_tr, i_va = int(len(dates) * .70), int(len(dates) * .85)
df["Split"] = np.where(df.Date < dates[i_tr], "train", np.where(df.Date < dates[i_va], "val", "test"))
m = {s: (df.Split == s).values for s in ("train", "val", "test")}
split_info = {s: {"baris": int(m[s].sum()), "mulai": str(df.Date[m[s]].min().date()),
                  "akhir": str(df.Date[m[s]].max().date()),
                  "minggu_libur": int(df[m[s]].query("Holiday_Flag==1").Date.nunique())} for s in m}
print(split_info)

# Scaler hanya fit pada train
def prepare(cols):
    sx = StandardScaler().fit(df.loc[m["train"], cols].values)
    return sx, sx.transform(df[cols].values).astype(np.float32)
sx_base, X_base = prepare(BASE)
sx, X = prepare(FULL)
y = df.Weekly_Sales.values
sy = StandardScaler().fit(y[m["train"]].reshape(-1, 1))
ys = sy.transform(y.reshape(-1, 1)).ravel().astype(np.float32)

# Sequence: 4 minggu s.d. minggu target (fitur minggu target hanya berisi lag masa lalu + variabel
# eksogen). Riwayat boleh melintasi batas split, sehingga semua model diuji pada baris yang SAMA.
# Minggu yang riwayatnya belum lengkap (awal train) dilewati.
def make_sequences():
    seq, idx = [], []
    for _, g in df.groupby("Store"):
        ids = g.index.to_numpy()
        for j in range(WINDOW - 1, len(ids)):
            seq.append(X[ids[j - WINDOW + 1:j + 1]]); idx.append(ids[j])
    return np.stack(seq), np.array(idx)
S, S_idx = make_sequences()
ms = {s: df.Split.values[S_idx] == s for s in m}

# %% 4. Visualisasi EDA
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].hist(raw.Weekly_Sales, bins=40); ax[0].set_title("Distribusi Weekly_Sales (USD)")
tot = df.groupby("Date").Weekly_Sales.sum(); ax[1].plot(tot.index, tot.values)
ax[1].axvline(dates[i_tr], color="orange", ls="--", label="mulai val")
ax[1].axvline(dates[i_va], color="red", ls="--", label="mulai test")
ax[1].set_title("Total penjualan mingguan"); ax[1].legend()
plt.tight_layout(); plt.savefig(P("outputs", "eda.png"), dpi=110); plt.show()

# %% 5. Math-in-code: satu neuron manual vs TensorFlow
x_s, w0, b0, target, lr = np.array([0.8, -0.5, 1.2]), np.array([0.4, 0.3, -0.2]), 0.1, 1.5, 0.05
z = w0 @ x_s + b0; a = max(0.0, z); loss0 = (target - a) ** 2
dz = -2 * (target - a) * (z > 0)
w1, b1 = w0 - lr * dz * x_s, b0 - lr * dz
loss1 = (target - max(0.0, w1 @ x_s + b1)) ** 2
wt, bt = tf.Variable(w0), tf.Variable(b0, dtype=tf.float64)
with tf.GradientTape() as tape:
    loss_tf = (target - tf.nn.relu(tf.reduce_sum(wt * x_s) + bt)) ** 2
gw, gb = tape.gradient(loss_tf, [wt, bt])
assert np.allclose(gw.numpy(), dz * x_s) and np.isclose(gb.numpy(), dz)
print(f"z={z:.4f} a={a:.4f} loss {loss0:.4f} -> {loss1:.4f}")
print("grad manual:", dz * x_s, dz, "| grad TF:", gw.numpy(), float(gb))

# %% 6. Fungsi model dan evaluasi
def metrics(t, p):
    return {"MAE": mean_absolute_error(t, p), "RMSE": mean_squared_error(t, p) ** .5, "R2": r2_score(t, p),
            "MAPE": np.mean(np.abs((t - p) / t)) * 100,
            "SMAPE": np.mean(2 * np.abs(t - p) / (np.abs(t) + np.abs(p))) * 100}

def build(kind, hidden=(64, 32), activation="relu", dropout=0.0, optimizer="adam", lr=1e-3, units=64):
    model = keras.Sequential(name=kind)
    if kind == "mlp":
        model.add(layers.Input((len(FULL),)))
        for u in hidden:
            model.add(layers.Dense(u, activation=activation, kernel_regularizer=regularizers.l2(1e-4)))
            if dropout: model.add(layers.Dropout(dropout))
    else:
        model.add(layers.Input((WINDOW, len(FULL))))
        model.add({"lstm": layers.LSTM, "gru": layers.GRU}[kind](units))
        if dropout: model.add(layers.Dropout(dropout))
        model.add(layers.Dense(32, activation="relu"))
    model.add(layers.Dense(1))
    opt = {"adam": keras.optimizers.Adam, "rmsprop": keras.optimizers.RMSprop}[optimizer](learning_rate=lr)
    model.compile(optimizer=opt, loss="mse")
    return model

inv = lambda p: sy.inverse_transform(np.asarray(p).reshape(-1, 1)).ravel()
rows, fitted, curves = [], {}, {}

def record(code, name, change, model, pred_va, pred_te, seconds, epochs_run=None):
    v, t = metrics(y[m["val"]], pred_va), metrics(y[m["test"]], pred_te)
    rows.append({"Kode": code, "Model": name, "Perubahan": change, "Val_MAE": v["MAE"], **t,
                 "Epoch": epochs_run, "Waktu_s": seconds})
    fitted[code] = (model, pred_te)
    print(f"{code} {name:24s} val MAE {v['MAE']:>10,.0f} | test MAE {t['MAE']:>10,.0f} R2 {t['R2']:.4f}")

def run_ridge(code, name, change, alpha, M):
    t0 = time.time()
    model = Ridge(alpha=alpha).fit(M[m["train"]], y[m["train"]])
    record(code, name, change, model, model.predict(M[m["val"]]), model.predict(M[m["test"]]), time.time() - t0)

def train_nn(kind, batch=32, seed=SEED, **kw):
    keras.utils.set_random_seed(seed)
    seq = kind != "mlp"
    Xa = S if seq else X
    ya = ys[S_idx] if seq else ys
    mk = ms if seq else m
    model = build(kind, **kw)
    es = keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True)
    h = model.fit(Xa[mk["train"]], ya[mk["train"]], validation_data=(Xa[mk["val"]], ya[mk["val"]]),
                  epochs=EPOCHS, batch_size=batch, verbose=0, callbacks=[es])
    pv = inv(model.predict(Xa[mk["val"]], verbose=0))
    pt = inv(model.predict(Xa[mk["test"]], verbose=0))
    return model, pv, pt, h.history

def run_nn(code, name, change, kind, **kw):
    t0 = time.time()
    model, pv, pt, hist = train_nn(kind, **kw)
    curves[code] = hist
    record(code, name, change, model, pv, pt, time.time() - t0, len(hist["loss"]))

# Pembanding naive: penjualan minggu lalu
NAIVE = metrics(y[m["test"]], df.Lag_1.values[m["test"]]); print("Naive (Lag_1):", NAIVE)

# %% 7. Eksperimen Ridge (E1-E3) - ubah parameter di sini saat demo
run_ridge("E1", "Ridge tanpa lag", "Baseline, fitur dasar", 1.0, X_base)
run_ridge("E2", "Ridge + lag", "Dibanding E1: tambah lag & rolling", 1.0, X)
run_ridge("E3", "Ridge alpha=10", "Dibanding E2: alpha 1 -> 10", 10.0, X)

# %% 8. Eksperimen MLP (E4-E9) - tiap eksperimen mengubah SATU hal dari E4
run_nn("E4", "MLP (64,32) ReLU", "Baseline ANN: Adam 1e-3, tanpa dropout", "mlp")
run_nn("E5", "MLP (128,64,32)", "Dibanding E4: arsitektur", "mlp", hidden=(128, 64, 32))
run_nn("E6", "MLP Tanh", "Dibanding E4: aktivasi", "mlp", activation="tanh")
run_nn("E7", "MLP RMSprop", "Dibanding E4: optimizer", "mlp", optimizer="rmsprop")
run_nn("E8", "MLP LR=5e-4", "Dibanding E4: learning rate", "mlp", lr=5e-4)
run_nn("E9", "MLP Dropout 0.2", "Dibanding E4: regularisasi", "mlp", dropout=0.2)

# %% 9. Deep learning sekuensial (E10-E11)
run_nn("E10", "LSTM 64", "Arsitektur sekuensial LSTM, window 4", "lstm", dropout=0.2)
run_nn("E11", "GRU 64", "Dibanding E10: LSTM -> GRU", "gru", dropout=0.2)

log = pd.DataFrame(rows).round(4)
log.to_csv(P("experiments", "experiment_log.csv"), index=False)
print(log.to_string(index=False))
print(f"E12 (manual neuron): loss {loss0:.4f} -> {loss1:.4f}, gradien sama dengan TensorFlow")

# %% 10. Kurva belajar
fig, ax = plt.subplots(2, 4, figsize=(16, 7))
for a_, (k, h) in zip(ax.ravel(), curves.items()):
    a_.plot(h["loss"], label="train"); a_.plot(h["val_loss"], label="val"); a_.set_title(k); a_.legend()
plt.tight_layout(); plt.savefig(P("outputs", "learning_curves.png"), dpi=100); plt.show()

# %% 11. Simpan artefak model
best_of = lambda codes: log[log.Kode.isin(codes)].sort_values("Val_MAE").Kode.iloc[0]
FAM = {"ridge": best_of(["E2", "E3"]), "mlp": best_of([f"E{i}" for i in range(4, 10)]),
       "lstm": "E10", "gru": "E11"}
# Dipilih dari rata-rata MAE validation 3 seed (experiments/seed_stability.csv, src/seed_stability.py):
# GRU 53.867 +/- 1.273 | LSTM 58.562 +/- 6.467 | MLP 62.212 +/- 1.934. Test tidak dipakai untuk memilih.
BEST_FAMILY = "gru"
joblib.dump({"x": sx, "y": sy}, P("models", "scalers.joblib"))
files = {}
for fam, code in FAM.items():
    model, pred = fitted[code]
    if fam == "ridge":
        files[fam] = "ridge.joblib"; joblib.dump(model, P("models", files[fam]))
    else:
        files[fam] = f"{fam}.keras"; model.save(P("models", files[fam]))
meta = {"model_terpilih": BEST_FAMILY, "dasar_pemilihan": "rata-rata MAE validation 3 seed terendah",
        "files": files, "eksperimen": FAM, "fitur_urut": FULL, "window": WINDOW, "target": "Weekly_Sales (USD)",
        "seed": SEED, "data": quality, "split": split_info, "naive_test": NAIVE,
        "rentang_train": {c: [float(df.loc[m["train"], c].min()), float(df.loc[m["train"], c].max())] for c in FULL},
        "metrik_test": {f: log.set_index("Kode").loc[c, ["Val_MAE", "MAE", "RMSE", "R2", "MAPE", "SMAPE"]].to_dict()
                        for f, c in FAM.items()},
        "versi": {"tensorflow": tf.__version__, "keras": keras.__version__, "scikit-learn": sklearn.__version__,
                  "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__}}
json.dump(meta, open(P("models", "metadata.json"), "w"), indent=2, default=float)

# %% 12. Keputusan bisnis (human-in-the-loop)
best_pred = fitted[FAM[BEST_FAMILY]][1]
t = df[m["test"]]
# Ambang prioritas dari penjualan TRAIN, bukan dari test
q25, q75 = np.quantile(y[m["train"]], [.25, .75])
biz = pd.DataFrame({"Store": t.Store.values, "Date": t.Date.dt.date, "Actual_Sales": y[m["test"]].round(2),
                    "Predicted_Sales": best_pred.round(2)})
biz.to_csv(P("outputs", "predictions_test.csv"), index=False)
json.dump({"q25": q25, "q75": q75, "loss0": loss0, "loss1": loss1}, open(P("outputs", "business.json"), "w"))
print("Model terpilih:", BEST_FAMILY, FAM[BEST_FAMILY])
