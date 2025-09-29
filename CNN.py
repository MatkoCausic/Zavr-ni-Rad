import os
import glob
import time
import json
import socket
import platform
from datetime import datetime
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, auc,
                             precision_recall_curve, average_precision_score)
from sklearn.utils.class_weight import compute_class_weight
import sklearn

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
plt.rcParams.update({"figure.dpi": 140, "savefig.bbox": "tight"})

directory_path = r"C:\Users\Matko\Desktop\Faks Shit\Završni Rad\Datasets\TrafficLabelling"
label_col_candidates = ["Label", "class", "label"]
random_state = 42

sample_rows = None

test_size = 0.20
val_size = 0.10 

batch_size = 512
epochs = 50
learning_rate = 1e-3
patience_es = 6
patience_rlr = 3

artifacts_dir = "cnn_ids_artifacts"

def load_all_csvs(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        raise FileNotFoundError(f"Nema CSV-ova u: {folder}")
    dfs = []
    total_rows = 0
    for f in files:
        print(f"Učitavam: {os.path.basename(f)} ...", flush=True)
        last_err = None
        for enc in ("utf-8", "cp1252", "latin1"):
            try:
                df = pd.read_csv(
                    f, low_memory=False, encoding=enc, on_bad_lines="skip"
                )
                break
            except UnicodeDecodeError as e:
                last_err = e
                continue
        else:
            raise last_err
        dfs.append(df)
        total_rows += len(df)
    print(f"Pronađeno CSV-ova: {len(files)} | Ukupno redaka: {total_rows}")
    df = pd.concat(dfs, axis=0, ignore_index=True)
    df.drop_duplicates(inplace=True)
    return df

def find_label_column(df):
    cols = [c.strip() for c in df.columns]
    df.rename(columns=dict(zip(df.columns, cols)), inplace=True)
    for cand in label_col_candidates:
        if cand in df.columns:
            return cand
    for c in df.columns:
        if c.lower().strip() in ("label", "class"):
            return c
    raise ValueError("Nisam našao kolonu s labelama. Ažuriraj 'label_col_candidates'.")

def clean_and_split(df, label_col):
    non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
    non_numeric = [c for c in non_numeric if c != label_col]
    if non_numeric:
        print(f"Uklanjam nenumeričke kolone ({len(non_numeric)}): {non_numeric[:6]}{'...' if len(non_numeric)>6 else ''}")
        df = df.drop(columns=non_numeric)

    df = df.replace([np.inf, -np.inf], np.nan)

    before = len(df)
    df = df[df[label_col].notna()].copy()
    dropped = before - len(df)
    if dropped:
        print(f"Izbacio {dropped} redaka bez labela (NaN u '{label_col}').")

    y_raw = df[label_col].astype(str).str.strip().values
    X = df.drop(columns=[label_col])

    nunique = X.nunique()
    zero_var_cols = nunique[nunique <= 1].index.tolist()
    if zero_var_cols:
        print(f"Uklanjam kolone sa 0 varijance: {len(zero_var_cols)}")
        X = X.drop(columns=zero_var_cols)

    print(f"Značajke nakon čišćenja: {X.shape[1]}")
    return X, y_raw

def preprocess(X_train, X_val, X_test):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler(with_mean=True, with_std=True)

    X_train = imputer.fit_transform(X_train)
    X_val   = imputer.transform(X_val)
    X_test  = imputer.transform(X_test)

    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    X_train = X_train.astype(np.float32)
    X_val   = X_val.astype(np.float32)
    X_test  = X_test.astype(np.float32)

    return X_train, X_val, X_test, imputer, scaler

def to_tf_dataset(X, y, batch_size, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(X), 100_000), seed=random_state)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

def build_cnn(input_len, n_classes, learning_rate):
    inp = layers.Input(shape=(input_len, 1))
    x = layers.BatchNormalization()(inp)

    x = layers.Conv1D(64, kernel_size=3, padding="same")(x)
    x = layers.ReLU()(x)
    x = layers.MaxPool1D(pool_size=2)(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Conv1D(128, kernel_size=3, padding="same")(x)
    x = layers.ReLU()(x)
    x = layers.MaxPool1D(pool_size=2)(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Conv1D(256, kernel_size=3, padding="same")(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(128)(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.4)(x)

    out = layers.Dense(n_classes, activation="softmax")(x)

    model = models.Model(inputs=inp, outputs=out)
    opt = optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

class LrLogger(callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if "lr" not in self.model.history.history:
            self.model.history.history["lr"] = []
        lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        self.model.history.history["lr"].append(lr)

def save_model_summary(model, out_dir):
    path = os.path.join(out_dir, "model_summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda s: f.write(s + "\n"))

def plot_history(history, out_dir):
    hist_dict = {k: np.asarray(v).ravel() for k, v in history.history.items()}
    L = min(len(x) for x in hist_dict.values())
    hist = pd.DataFrame({k: v[:L] for k, v in hist_dict.items() if len(v) >= L})
    hist.to_csv(os.path.join(out_dir, "training_history.csv"), index=False)

    plt.figure()
    plt.plot(hist["loss"], label="train")
    if "val_loss" in hist: plt.plot(hist["val_loss"], label="val")
    plt.xlabel("Epoka"); plt.ylabel("Gubitak"); plt.title("Trening gubitak"); plt.legend()
    plt.savefig(os.path.join(out_dir, "history_loss.png")); plt.close()

    if "accuracy" in hist:
        plt.figure()
        plt.plot(hist["accuracy"], label="train")
        if "val_accuracy" in hist: plt.plot(hist["val_accuracy"], label="val")
        plt.xlabel("Epoka"); plt.ylabel("Točnost"); plt.title("Trening točnost"); plt.legend()
        plt.savefig(os.path.join(out_dir, "history_accuracy.png")); plt.close()

    if "lr" in hist:
        plt.figure()
        plt.plot(hist["lr"])
        plt.xlabel("Epoka"); plt.ylabel("Learning rate"); plt.title("Promjena stope učenja")
        plt.savefig(os.path.join(out_dir, "history_lr.png")); plt.close()

def confusion_and_report(y_true, y_pred, class_names, out_dir):
    cm = confusion_matrix(y_true, y_pred)
    cmn = (cm.T / np.maximum(cm.sum(axis=1), 1)).T

    pd.DataFrame(cm, index=class_names, columns=class_names)\
        .to_csv(os.path.join(out_dir, "confusion_matrix_raw.csv"), encoding="utf-8")
    pd.DataFrame(cmn, index=class_names, columns=class_names)\
        .to_csv(os.path.join(out_dir, "confusion_matrix_normalized.csv"), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(max(8, len(class_names)*0.5), max(6, len(class_names)*0.5)))
    im = ax.imshow(cmn, aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set_xticks(np.arange(len(class_names))); ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right"); ax.set_yticklabels(class_names)
    ax.set_xlabel("Predikcija"); ax.set_ylabel("Stvarna klasa"); ax.set_title("Konfuzijska matrica (normalizirana)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png")); plt.close()

    rep = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, digits=4)
    df_rep = pd.DataFrame(rep).transpose()
    df_rep.to_csv(os.path.join(out_dir, "classification_report.csv"), encoding="utf-8")

    class_only = df_rep.loc[class_names, ["precision", "recall", "f1-score"]]
    ax = class_only.plot(kind="bar", figsize=(max(8, len(class_names)*0.5), 6))
    ax.set_title("Prec/Rec/F1 po klasi"); ax.set_ylabel("Vrijednost"); plt.xticks(rotation=45, ha="right")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "per_class_bars.png")); plt.close()

def roc_pr_curves(y_true, y_proba, class_names, out_dir):
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=np.arange(n_classes))

    try:
        auc_macro = roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr")
        auc_micro = roc_auc_score(y_bin, y_proba, average="micro", multi_class="ovr")
    except Exception:
        auc_macro = auc_micro = float("nan")

    try:
        ap_macro = average_precision_score(y_bin, y_proba, average="macro")
        ap_micro = average_precision_score(y_bin, y_proba, average="micro")
    except Exception:
        ap_macro = ap_micro = float("nan")

    fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), y_proba.ravel())
    plt.figure()
    plt.plot(fpr_micro, tpr_micro, label=f"micro-avg ROC (AUC={auc_micro:.3f})")
    plt.plot([0,1],[0,1], linestyle="--", label="slučajno")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC krivulja (micro)"); plt.legend()
    plt.savefig(os.path.join(out_dir, "roc_micro.png")); plt.close()

    precision, recall, _ = precision_recall_curve(y_bin.ravel(), y_proba.ravel())
    plt.figure()
    plt.plot(recall, precision, label=f"micro-avg PR (AP={ap_micro:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall (micro)")
    plt.legend()
    plt.savefig(os.path.join(out_dir, "pr_micro.png")); plt.close()

    pd.DataFrame({
        "metric": ["ROC_AUC_macro","ROC_AUC_micro","PR_AP_macro","PR_AP_micro"],
        "value": [auc_macro, auc_micro, ap_macro, ap_micro]
    }).to_csv(os.path.join(out_dir, "auc_summary.csv"), index=False, encoding="utf-8")

def topk_accuracy(y_true, y_proba, k=3):
    idx_topk = np.argpartition(-y_proba, kth=k-1, axis=1)[:, :k]
    hits = (idx_topk == y_true.reshape(-1,1)).any(axis=1)
    return float(hits.mean())

def save_misclassified(y_true, y_pred, y_proba, class_names, out_dir, max_rows=5000):
    wrong = np.where(y_true != y_pred)[0]
    if wrong.size == 0:
        return
    take = wrong[:max_rows]
    df = pd.DataFrame({
        "true": [class_names[i] for i in y_true[take]],
        "pred": [class_names[i] for i in y_pred[take]],
        "pred_prob": y_proba[take, y_pred[take]],
        "true_prob": y_proba[take, y_true[take]],
        "idx": take
    })
    df.to_csv(os.path.join(out_dir, "misclassified_samples.csv"), index=False, encoding="utf-8")

def env_info():
    gpus = [d.name for d in tf.config.list_physical_devices("GPU")]
    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "hostname": socket.gethostname(),
        "gpus": gpus,
        "platform": platform.platform(),
    }

def manifest(params, timings, out_dir):
    man = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "params": params,
        "timings": timings,
        "env": env_info()
    }
    with open(os.path.join(out_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=2)

def main():
    t0 = time.time()
    os.makedirs(artifacts_dir, exist_ok=True)

    df = load_all_csvs(directory_path)
    label_col = find_label_column(df)
    print(f"Korištena kolona labela: '{label_col}'")

    X, y_raw = clean_and_split(df, label_col)
    del df

    if sample_rows is not None and sample_rows < len(X):
        print(f"Uzimam uzorak od {sample_rows} redaka (quick run).")
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X), size=sample_rows, replace=False)
        X = X.iloc[idx].reset_index(drop=True)
        y_raw = np.array(y_raw)[idx]

    vc = pd.Series(y_raw).value_counts()
    too_small = vc[vc < 2]
    if len(too_small) > 0:
        print("Upozorenje: klase s < 2 uzorka će biti izbačene (potrebno za stratify):")
        for k, v in too_small.items():
            print(f"  - {k}: {v}")
        mask_keep = ~pd.Series(y_raw).isin(too_small.index)
        X = X.loc[mask_keep].reset_index(drop=True)
        y_raw = pd.Series(y_raw)[mask_keep.values].to_numpy()

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = le.classes_
    n_classes = len(class_names)
    print(f"Broj klasa: {n_classes} -> {list(class_names)}")

    cnt = Counter(y_raw)
    print("Distribucija klasa (prije enkodiranja) — top 10:")
    for k, v in sorted(cnt.items(), key=lambda x: -x[1])[:10]:
        print(f"  {k}: {v}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size, random_state=random_state, stratify=y_train
    )

    X_train, X_val, X_test, imputer, scaler = preprocess(X_train, X_val, X_test)

    n_features = X_train.shape[1]
    X_train = X_train.reshape((-1, n_features, 1))
    X_val   = X_val.reshape((-1, n_features, 1))
    X_test  = X_test.reshape((-1, n_features, 1))

    classes = np.unique(y_train)
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, cw)}
    print(f"Class weights: {class_weight}")

    ds_train = to_tf_dataset(X_train, y_train, batch_size, shuffle=True)
    ds_val   = to_tf_dataset(X_val,   y_val,   batch_size)
    ds_test  = to_tf_dataset(X_test,  y_test,  batch_size)

    model = build_cnn(input_len=n_features, n_classes=n_classes, learning_rate=learning_rate)
    model.summary()

    cbs = [
        callbacks.EarlyStopping(monitor="val_loss", patience=patience_es, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=patience_rlr, min_lr=1e-5, verbose=1),
        callbacks.ModelCheckpoint(
            filepath=os.path.join(artifacts_dir, "ckpt_best.keras"),
            monitor="val_loss", save_best_only=True, verbose=1
        ),
        LrLogger(),
    ]

    t_train0 = time.time()
    history = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=epochs,
        class_weight=class_weight,
        verbose=2,
        callbacks=cbs
    )
    t_train = time.time() - t_train0

    test_loss, test_acc = model.evaluate(ds_test, verbose=0)
    print(f"\nTest loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}")

    y_pred_probs = model.predict(ds_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\n=== KLASIFIKACIJSKI IZVJEŠTAJ ===")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=4))

    print("=== KONF. MATRICA ===")
    print(confusion_matrix(y_test, y_pred))

    t_inf0 = time.time()
    _ = model.predict(ds_test, verbose=0)
    t_inf = time.time() - t_inf0
    n_test = len(y_test)
    sps = n_test / max(t_inf, 1e-9)
    print(f"Inferencijska brzina: ~{sps:,.1f} uzoraka/s (batch={batch_size})")

    os.makedirs(artifacts_dir, exist_ok=True)
    model.save(os.path.join(artifacts_dir, "cnn_ids_model.keras"))
    export_dir = os.path.join(artifacts_dir, "export")
    model.export(export_dir)

    np.save(os.path.join(artifacts_dir, "label_classes.npy"), class_names)
    np.save(os.path.join(artifacts_dir, "scaler_mean.npy"), getattr(scaler, "mean_", None))
    np.save(os.path.join(artifacts_dir, "scaler_scale.npy"), getattr(scaler, "scale_", None))

    save_model_summary(model, artifacts_dir)
    plot_history(history, artifacts_dir)
    confusion_and_report(y_test, y_pred, class_names, artifacts_dir)
    roc_pr_curves(y_test, y_pred_probs, class_names, artifacts_dir)
    save_misclassified(y_test, y_pred, y_pred_probs, class_names, artifacts_dir)

    top3 = topk_accuracy(y_test, y_pred_probs, k=3)
    pd.DataFrame({
        "metric": ["test_accuracy", "test_loss", "top3_accuracy", "n_test", "samples_per_sec"],
        "value": [test_acc, test_loss, top3, n_test, sps]
    }).to_csv(os.path.join(artifacts_dir, "metrics_summary.csv"), index=False, encoding="utf-8")

    params = {
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "patience_es": patience_es,
        "patience_rlr": patience_rlr,
        "test_size": test_size,
        "val_size": val_size,
        "random_state": random_state,
        "n_features": int(n_features),
        "n_classes": int(n_classes),
        "class_weight": class_weight,
    }
    timings = {
        "total_sec": time.time() - t0,
        "train_sec": t_train,
        "infer_sec": t_inf,
        "n_test": n_test
    }
    manifest(params, timings, artifacts_dir)

    print(f"\nGotovo za {timings['total_sec']:.1f}s | Trening: {timings['train_sec']:.1f}s | Artefakti spremljeni u: {artifacts_dir}")

if __name__ == "__main__":
    tf.random.set_seed(random_state)
    np.random.seed(random_state)
    main()
