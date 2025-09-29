import os, glob, json, warnings, random, time, datetime, pathlib, sys
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, balanced_accuracy_score,
                             roc_curve, auc, average_precision_score,
                             precision_recall_curve)
from sklearn.impute import SimpleImputer
import joblib

import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, callbacks, models, backend as K

directory_path = r"C:\Users\Matko\Desktop\Faks Shit\Završni Rad\Datasets\TrafficLabelling"

RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SPLIT = 0.10

EPOCHS = 60
BATCH_SIZE = 1024
LEARNING_RATE = 1e-3

MULTICLASS_MODE = True

MIN_SAMPLES_PER_CLASS = 0

np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)
warnings.filterwarnings("ignore", category=FutureWarning)

START_TS = datetime.datetime.now()
RUN_STAMP = START_TS.strftime("%Y-%m-%d_%H-%M-%S")
RESULTS_DIR = pathlib.Path(f"results_dnn_{RUN_STAMP}")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOCK_PATH = RESULTS_DIR.parent / "dnn_run.lock"

def ensure_single_run(lock_path=LOCK_PATH, stale_hours=6):
    """Jednostavan file-lock da spriječi duplo pokretanje (npr. iz dvostrukog klika)."""
    if lock_path.exists():
        try:
            with open(lock_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            ts = datetime.datetime.fromisoformat(meta.get("start_time"))
            age_h = (datetime.datetime.now() - ts).total_seconds()/3600.0
            if age_h < stale_hours:
                print(f"[LOCK] Već postoji aktivna instanca (start={ts}, pid={meta.get('pid')}). Izlazim.")
                sys.exit(0)
            else:
                print(f"[LOCK] Nađen stari lock (> {stale_hours}h). Nastavljam i prepisujem lock.")
        except Exception:
            print("[LOCK] Lock postoji, ali je oštećen — prepisujem.")
    with open(lock_path, "w", encoding="utf-8") as f:
        json.dump({"pid": os.getpid(), "start_time": datetime.datetime.now().isoformat()}, f, indent=2)

def clear_lock(lock_path=LOCK_PATH):
    try:
        if lock_path.exists():
            lock_path.unlink()
    except Exception:
        pass

def save_fig(fig, name, dpi=220):
    out = RESULTS_DIR / name
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out

def read_csv_robust(fp):
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            return pd.read_csv(fp, low_memory=False, encoding=enc, on_bad_lines="skip")
        except UnicodeDecodeError:
            continue
    with open(fp, "r", encoding="latin1", errors="replace") as f:
        return pd.read_csv(f, low_memory=False, on_bad_lines="skip")

def find_label_column(cols):
    keys = {"label", "class", "attack", "attack_cat", "category"}
    norm = {c: c.strip().lower() for c in cols}
    for c, nc in norm.items():
        if nc in keys:
            return c
    return None

def clean_columns(df):
    df = df.rename(columns=lambda c: c.strip())
    drop_candidates = [c for c in df.columns
                       if c.strip().lower() in {"source ip", "destination ip", "timestamp"}]
    df = df.drop(columns=[c for c in drop_candidates if c in df.columns], errors='ignore')
    return df

def coerce_numeric(df, exclude_cols):
    for c in df.columns:
        if c in exclude_cols:
            continue
        if df[c].dtype == object:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df

def class_balanced_weights(y, beta=0.999):
    classes, counts = np.unique(y, return_counts=True)
    eff_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / np.maximum(eff_num, 1e-8)
    weights = weights / weights.mean()
    weights = np.clip(weights, 0.5, 10.0)
    return {int(c): float(w) for c, w in zip(classes, weights)}

def build_model(input_dim, n_classes, lr=LEARNING_RATE):
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Dense(512, kernel_initializer="he_normal")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.30)(x)

    x = layers.Dense(256, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.30)(x)

    x = layers.Dense(128, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.20)(x)

    outputs = layers.Dense(n_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs)
    opt = tf.keras.optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def read_all_csvs(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        raise FileNotFoundError(f"Nisam našao CSV-ove u: {folder}")
    print(f"Pronađeno CSV-ova: {len(files)}")

    dfs, label_col_global = [], None
    for fp in files:
        print(f"Čitam: {os.path.basename(fp)}")
        df = read_csv_robust(fp)
        df = clean_columns(df)
        if label_col_global is None:
            cand = find_label_column(df.columns)
            if cand is not None:
                label_col_global = cand
        print(f"  -> učitano: {len(df):,} redaka, {df.shape[1]} stupaca")
        dfs.append(df)

    data = pd.concat(dfs, ignore_index=True)
    print(f"Spojeno: {data.shape[0]:,} redaka, {data.shape[1]} stupaca")

    if label_col_global is None:
        obj_cols = [c for c in data.columns if data[c].dtype == object]
        best = None
        for c in obj_cols:
            nunique = data[c].nunique(dropna=True)
            if 1 < nunique < 100:
                best = c; break
        if best is None:
            raise ValueError("Nisam detektirao stupac s labelom (npr. 'Label').")
        label_col_global = best

    print(f"Detektirani stupac za labelu: '{label_col_global}'")
    return data, label_col_global

def preprocess_labels(data, label_col):
    lbl = data[label_col].astype(str).str.strip()
    lbl = lbl.str.replace("\u2013", "-", regex=False).str.replace("\u2014", "-", regex=False)

    mask_valid = ~lbl.str.lower().isin(["", "nan", "none"])
    data = data.loc[mask_valid].copy()
    data[label_col] = lbl[mask_valid]

    merge_map = {
        "Web Attack - Brute Force": "WebAttack",
        "Web Attack - Sql Injection": "WebAttack",
        "Web Attack - XSS": "WebAttack",
        "FTP-Patator": "Patator",
        "SSH-Patator": "Patator",
    }
    data[label_col] = data[label_col].replace(merge_map)

    if not MULTICLASS_MODE:
        data[label_col] = np.where(data[label_col].str.upper() == "BENIGN", "BENIGN", "ATTACK")

    if MIN_SAMPLES_PER_CLASS > 0:
        cnt = data[label_col].value_counts()
        keep = cnt[cnt >= MIN_SAMPLES_PER_CLASS].index
        dropped = set(cnt.index) - set(keep)
        if dropped:
            print(f"Upozorenje: odbacujem klase s <{MIN_SAMPLES_PER_CLASS} uzoraka: {sorted(dropped)}")
        data = data[data[label_col].isin(keep)].copy()

    dist = data[label_col].value_counts().to_dict()
    print("Distribucija labela (nakon čišćenja/spajanja):")
    for k, v in sorted(dist.items(), key=lambda x: (-x[1], x[0])):
        print(f"{k:>20}: {v:,}")
    return data

def plot_history(history):
    hist = pd.DataFrame(history.history)
    hist.to_csv(RESULTS_DIR / "history.csv", index=False, encoding="utf-8")
    fig = plt.figure(figsize=(7,4))
    plt.plot(hist["loss"], label="train")
    if "val_loss" in hist: plt.plot(hist["val_loss"], label="val")
    plt.title("Loss po epohama"); plt.xlabel("Epoh"); plt.ylabel("Loss"); plt.legend()
    save_fig(fig, "loss_curve.png")
    fig = plt.figure(figsize=(7,4))
    plt.plot(hist["accuracy"], label="train")
    if "val_accuracy" in hist: plt.plot(hist["val_accuracy"], label="val")
    plt.title("Accuracy po epohama"); plt.xlabel("Epoh"); plt.ylabel("Accuracy"); plt.legend()
    save_fig(fig, "accuracy_curve.png")

def plot_confusions(cm, classes):
    fig = plt.figure(figsize=(8,6))
    im = plt.imshow(cm, interpolation='nearest', aspect="auto")
    plt.title("Matrica zabune (brojevi)"); plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=90)
    plt.yticks(tick_marks, classes)
    plt.tight_layout(); plt.ylabel('Stvarna klasa'); plt.xlabel('Predikcija')
    save_fig(fig, "confusion_matrix.png")

    with np.errstate(invalid='ignore'):
        cmn = cm.astype('float') / np.maximum(cm.sum(axis=1)[:, np.newaxis], 1)
    cmn = np.nan_to_num(cmn)
    fig = plt.figure(figsize=(8,6))
    im = plt.imshow(cmn, interpolation='nearest', aspect="auto")
    plt.title("Matrica zabune (normalizirano po redovima)"); plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=90)
    plt.yticks(tick_marks, classes)
    plt.tight_layout(); plt.ylabel('Stvarna klasa'); plt.xlabel('Predikcija')
    save_fig(fig, "confusion_matrix_norm.png")

def plot_class_distribution(class_counts, classes):
    fig = plt.figure(figsize=(8,4))
    xs = np.arange(len(classes))
    plt.bar(xs, [class_counts.get(i,0) for i in range(len(classes))])
    plt.xticks(xs, classes, rotation=90)
    plt.title("Distribucija klasa (train+test)"); plt.ylabel("Broj uzoraka")
    plt.tight_layout()
    save_fig(fig, "class_distribution.png")

def plot_roc_pr(y_true_int, y_prob, classes):
    n_classes = len(classes)
    y_true = np.eye(n_classes)[y_true_int]
    fpr_micro, tpr_micro, _ = roc_curve(y_true.ravel(), y_prob.ravel())
    auc_micro = auc(fpr_micro, tpr_micro)

    aucs = []
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_prob[:, i])
        aucs.append(auc(fpr, tpr))
    auc_macro = float(np.mean(aucs))

    fig = plt.figure(figsize=(7,5))
    plt.plot(fpr_micro, tpr_micro, label=f"micro-avg ROC (AUC={auc_micro:.3f})")
    plt.plot([0,1],[0,1],'--', linewidth=1)
    plt.title("ROC krivulja (micro/macro)"); plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.legend(); plt.grid(True, alpha=0.3)
    save_fig(fig, "roc_micro_macro.png")

    precision_micro, recall_micro, _ = precision_recall_curve(y_true.ravel(), y_prob.ravel())
    ap_micro = average_precision_score(y_true, y_prob, average="micro")
    aps = []
    for i in range(n_classes):
        aps.append(average_precision_score(y_true[:, i], y_prob[:, i]))
    ap_macro = float(np.mean(aps))

    fig = plt.figure(figsize=(7,5))
    plt.plot(recall_micro, precision_micro, label=f"micro-avg PR (AP={ap_micro:.3f})")
    plt.title("Precision-Recall (micro/macro)"); plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.legend(); plt.grid(True, alpha=0.3)
    save_fig(fig, "pr_micro_macro.png")

def main():
    ensure_single_run()

    t0_total = time.time()

    data, label_col = read_all_csvs(directory_path)

    data = clean_columns(data)
    data = preprocess_labels(data, label_col)

    y_raw = data[label_col].astype(str)
    X = data.drop(columns=[label_col])
    X = coerce_numeric(X, exclude_cols=[])
    X = X.select_dtypes(include=[np.number]).copy()

    num_inf_pos = np.isposinf(X.to_numpy()).sum()
    num_inf_neg = np.isneginf(X.to_numpy()).sum()
    if num_inf_pos or num_inf_neg:
        print(f"Upozorenje: pronađeno +inf: {num_inf_pos}, -inf: {num_inf_neg} -> pretvaram u NaN.")
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    if not np.isfinite(X.to_numpy()).all():
        print("Upozorenje: pronađene ne-finite vrijednosti nakon zamjene; pretvaram preostale u NaN.")
        arr = X.to_numpy()
        arr[~np.isfinite(arr)] = np.nan
        X.loc[:, :] = arr

    nun = X.nunique()
    constant_cols = nun[nun <= 1].index.tolist()
    if constant_cols:
        X.drop(columns=constant_cols, inplace=True)

    print(f"Numeričke značajke nakon čišćenja: {X.shape[1]}")

    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)

    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_imp).astype(np.float32)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    total_counts = dict(zip(range(len(le.classes_)), np.bincount(y)))
    plot_class_distribution(total_counts, list(le.classes_))
    pd.DataFrame({"class": le.classes_, "count": [total_counts.get(i,0) for i in range(len(le.classes_))]}).to_csv(
        RESULTS_DIR / "class_counts.csv", index=False, encoding="utf-8"
    )

    cw = class_balanced_weights(y_train, beta=0.999)
    print("Class weights (CB ograničene):", cw)

    model = build_model(input_dim=X_train.shape[1], n_classes=len(le.classes_))

    ckpt_path = RESULTS_DIR / "best_dnn.keras"
    cb = [
        callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
        callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True)
    ]

    t0_fit = time.time()
    history = model.fit(
        X_train, y_train,
        validation_split=VALIDATION_SPLIT,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=cw,
        callbacks=cb,
        verbose=2
    )
    fit_time = time.time() - t0_fit
    plot_history(history)

    t0_pred = time.time()
    y_pred_prob = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    pred_time = time.time() - t0_pred
    n_test = len(X_test)
    throughput = n_test / max(pred_time, 1e-9)

    y_pred = np.argmax(y_pred_prob, axis=1)

    acc = accuracy_score(y_test, y_pred)
    bacc = balanced_accuracy_score(y_test, y_pred)
    print("\n=== REZULTATI (DNN) ===")
    print(f"Accuracy:          {acc*100:.4f}%")
    print(f"Balanced accuracy: {bacc*100:.4f}%\n")

    target_names = [str(c) for c in le.classes_]
    report_dict = classification_report(y_test, y_pred, target_names=target_names, digits=4, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(RESULTS_DIR / "classification_report.csv", encoding="utf-8")

    cm = confusion_matrix(y_test, y_pred)
    pd.DataFrame(cm, index=target_names, columns=target_names).to_csv(RESULTS_DIR / "confusion_matrix.csv", encoding="utf-8")
    with np.errstate(invalid='ignore'):
        cmn = cm.astype('float') / np.maximum(cm.sum(axis=1)[:, np.newaxis], 1)
    cmn = np.nan_to_num(cmn)
    pd.DataFrame(cmn, index=target_names, columns=target_names).to_csv(
        RESULTS_DIR / "confusion_matrix_normalized.csv", encoding="utf-8"
    )
    plot_confusions(cm, target_names)

    off = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i,j] > 0:
                off.append((target_names[i], target_names[j], int(cm[i,j])))
    off_sorted = sorted(off, key=lambda x: -x[2])[:20]
    pd.DataFrame(off_sorted, columns=["true","pred","count"]).to_csv(RESULTS_DIR / "top_confusions.csv", index=False, encoding="utf-8")

    if len(target_names) >= 2:
        try:
            plot_roc_pr(y_test, y_pred_prob, target_names)
        except Exception as e:
            print(f"[Upozorenje] ROC/PR plot nije uspio: {e}")

    model.save(RESULTS_DIR / "best_dnn_final.keras")
    joblib.dump(scaler, RESULTS_DIR / "scaler.pkl")
    joblib.dump(imputer, RESULTS_DIR / "imputer.pkl")
    joblib.dump(le, RESULTS_DIR / "label_encoder.pkl")
    with open(RESULTS_DIR / "feature_columns.json", "w", encoding="utf-8") as f:
        json.dump({"columns": list(X.columns)}, f, ensure_ascii=False, indent=2)

    total_time = time.time() - t0_total
    params_trainable = int(np.sum([K.count_params(w) for w in model.trainable_weights]))
    params_total = int(np.sum([K.count_params(w) for w in model.weights]))
    meta = {
        "run_started": START_TS.isoformat(),
        "run_folder": str(RESULTS_DIR),
        "dataset": {"rows_total": int(len(data)), "features_used": int(X.shape[1]), "n_classes": int(len(target_names))},
        "split": {"test_size": TEST_SIZE, "validation_split": VALIDATION_SPLIT, "n_test": int(n_test)},
        "metrics": {
            "accuracy": float(acc), "balanced_accuracy": float(bacc),
            "roc_auc_micro_macro": None,
        },
        "timings_sec": {"fit": float(fit_time), "predict": float(pred_time), "total": float(total_time)},
        "throughput_samples_per_sec": float(throughput),
        "model_params": {"trainable": params_trainable, "total": params_total},
        "config": {
            "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
            "multiclass_mode": MULTICLASS_MODE, "min_samples_per_class": MIN_SAMPLES_PER_CLASS,
            "random_state": RANDOM_STATE
        },
        "artifacts": [
            "history.csv", "classification_report.csv", "confusion_matrix.csv", "confusion_matrix_normalized.csv",
            "class_counts.csv", "top_confusions.csv",
            "loss_curve.png", "accuracy_curve.png", "confusion_matrix.png", "confusion_matrix_norm.png",
            "roc_micro_macro.png", "pr_micro_macro.png",
            "best_dnn.keras (checkpoint)", "best_dnn_final.keras",
            "scaler.pkl", "imputer.pkl", "label_encoder.pkl", "feature_columns.json"
        ]
    }
    with open(RESULTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\nArtefakti spremljeni u:", RESULTS_DIR)
    print("Ključne datoteke: history.csv, classification_report.csv, confusion_matrix*.csv/png, roc_*.png, pr_*.png")
    print(f"Vrijeme: treniranje={fit_time/60:.1f} min, predikcija={pred_time:.2f} s, ukupno={total_time/60:.1f} min")
    clear_lock()

if __name__ == "__main__":
    try:
        main()
    finally:
        clear_lock()
