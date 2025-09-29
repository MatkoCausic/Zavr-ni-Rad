import os, glob, time, warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report

from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor

warnings.filterwarnings("ignore")

directory_path = r"C:\Users\Matko\Desktop\Faks Shit\Završni Rad\Datasets\TrafficLabelling"
RANDOM_STATE = 42
TEST_SIZE = 0.20

ROWS_PER_FILE = None

NON_NUMERIC_HINTS = {"Source IP", "Destination IP", "Timestamp", "Flow ID"}


def find_csvs(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        raise FileNotFoundError(f"Nema CSV-ova u: {folder}")
    return files


def read_concat_csvs(files, rows_per_file=None):
    dfs = []
    for f in files:
        last_err = None
        used_encoding = None
        for enc in (None, "utf-8", "utf-8-sig", "cp1252", "latin1"):
            try:
                kw = dict(low_memory=False, nrows=rows_per_file)
                if enc is not None:
                    kw["encoding"] = enc
                df = pd.read_csv(f, **kw)
                used_encoding = enc or "utf-8(default)"
                break
            except UnicodeDecodeError as e:
                last_err = e
                continue
        if used_encoding is None:
            df = pd.read_csv(
                f, low_memory=False, nrows=rows_per_file,
                encoding="latin1", on_bad_lines="warn"
            )
            used_encoding = "latin1(on_bad_lines=warn)"
            print(f"Upozorenje: {os.path.basename(f)} čitan s latin1 zbog greške: {last_err}")

        print(f"Učitano: {os.path.basename(f)}  -> {len(df):,} redaka  [encoding={used_encoding}]")
        dfs.append(df)

    big = pd.concat(dfs, axis=0, ignore_index=True)
    print(f"Ukupno učitano: {len(big):,} redaka, {big.shape[1]} stupaca")
    return big


def clean_columns(df):
    df = df.copy()
    df.columns = [c.strip().replace("  ", " ") for c in df.columns]
    return df


def drop_non_numeric(df, label_col):
    non_num_cols = [c for c in df.columns if c != label_col and not pd.api.types.is_numeric_dtype(df[c])]
    for hint in NON_NUMERIC_HINTS:
        if hint in df.columns:
            non_num_cols.append(hint)
        if f" {hint}" in df.columns:
            non_num_cols.append(f" {hint}")
    non_num_cols = sorted(set(non_num_cols))
    if non_num_cols:
        print(f"Brisanje ne-numeričkih stupaca ({len(non_num_cols)}): {non_num_cols[:6]}{' ...' if len(non_num_cols)>6 else ''}")
        df = df.drop(columns=non_num_cols, errors="ignore")
    return df


def fix_infinities(df, label_col):
    df = df.copy()
    feat_cols = [c for c in df.columns if c != label_col]
    df[feat_cols] = df[feat_cols].apply(pd.to_numeric, errors='coerce')
    num_vals = df[feat_cols].to_numpy()
    inf_mask = np.isinf(num_vals)
    if inf_mask.any():
        cols_with_inf = list(np.array(feat_cols)[inf_mask.any(axis=0)])
        print(f"Stupci s ±inf vrijednostima: {cols_with_inf}")
    df[feat_cols] = df[feat_cols].replace([np.inf, -np.inf], np.nan)
    return df


def main():
    t0 = time.time()
    files = find_csvs(directory_path)
    data = read_concat_csvs(files, rows_per_file=ROWS_PER_FILE)
    data = clean_columns(data)

    label_candidates = [c for c in data.columns if c.strip().lower() == "label"]
    if not label_candidates:
        raise ValueError("Nisam našao stupac 'Label' (ili ' Label').")
    LABEL_COL = label_candidates[0]

    data = drop_non_numeric(data, LABEL_COL)
    data = fix_infinities(data, LABEL_COL)

    data = data[~data[LABEL_COL].isna()].reset_index(drop=True)

    X = data.drop(columns=[LABEL_COL])
    y_raw = data[LABEL_COL].astype(str).str.strip()

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = np.array(le.classes_)
    print(f"Broj klasa: {len(class_names)} -> {class_names[:10]}{' ...' if len(class_names)>10 else ''}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    preproc = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
    ])

    print("\n=== Trening: Linear Regression (OVR baseline) ===")
    Xtr = preproc.fit_transform(X_train)
    Xte = preproc.transform(X_test)

    try:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    except TypeError:
        ohe = OneHotEncoder(sparse=False, handle_unknown="ignore")
    Ytr_oh = ohe.fit_transform(y_train.reshape(-1, 1))

    linreg_ovr = MultiOutputRegressor(LinearRegression(n_jobs=None))
    linreg_ovr.fit(Xtr, Ytr_oh)

    Y_scores = linreg_ovr.predict(Xte)
    y_pred_idx = Y_scores.argmax(axis=1)
    cats = ohe.categories_[0].astype(int)
    y_pred = cats[y_pred_idx]

    acc = accuracy_score(y_test, y_pred)
    bacc = balanced_accuracy_score(y_test, y_pred)
    mf1 = f1_score(y_test, y_pred, average='macro')

    print("Rezultati — Linear Regression (OVR):")
    print(f"  Accuracy:          {acc:.4f}")
    print(f"  Balanced accuracy: {bacc:.4f}")
    print(f"  F1 (macro):        {mf1:.4f}")
    print("\nIzvještaj klasifikacije:")
    print(classification_report(le.inverse_transform(y_test),
                                le.inverse_transform(y_pred),
                                zero_division=0))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import classification_report as cr_dict, confusion_matrix

    out_dir = "viz_linreg_ovr"
    os.makedirs(out_dir, exist_ok=True)

    report = cr_dict(
        y_test, y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    df_report = pd.DataFrame(report).transpose().reset_index().rename(columns={'index': 'class'})
    csv_path = os.path.join(out_dir, "linreg_ovr_classification_report.csv")
    df_report.to_csv(csv_path, index=False)
    print(f"[OK] CSV spremljen: {csv_path}")

    df_classes = df_report[~df_report['class'].isin(['accuracy', 'macro avg', 'weighted avg'])].copy()
    df_top = df_classes.sort_values('support', ascending=False).head(12)

    def barh_metric(metric_name):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(df_top['class'], df_top[metric_name])
        ax.set_xlabel(metric_name.title())
        ax.set_ylabel("Klasa (top-12 po supportu)")
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
        ax.set_title(f"Linear Regression (OvR) — {metric_name.title()} po klasama (top-12)")
        plt.tight_layout()
        out = os.path.join(out_dir, f"linreg_ovr_top12_{metric_name}.png")
        plt.savefig(out, dpi=150)
        plt.close(fig)
        print(f"[OK] Graf spremljen: {out}")

    for m in ['precision', 'recall', 'f1-score']:
        barh_metric(m)

    top_classes = df_top['class'].tolist()
    name_to_idx = {name: i for i, name in enumerate(class_names)}
    top_idx = np.array([name_to_idx[c] for c in top_classes], dtype=int)

    mask = np.isin(y_test, top_idx)
    cm = confusion_matrix(
        y_test[mask],
        y_pred[mask],
        labels=top_idx,
        normalize='true'
    )

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, aspect='auto')
    ax.set_xticks(range(len(top_classes)))
    ax.set_yticks(range(len(top_classes)))
    ax.set_xticklabels(top_classes, rotation=90)
    ax.set_yticklabels(top_classes)
    ax.set_title("Linear Regression (OvR) — Normalizirana konfuzijska matrica (top-12)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0.01:
                ax.text(j, i, f"{val:.2f}", ha='center', va='center', fontsize=7)

    plt.tight_layout()
    out_cm = os.path.join(out_dir, "linreg_ovr_confusion_top12_norm.png")
    plt.savefig(out_cm, dpi=150)
    plt.close(fig)
    print(f"[OK] Graf spremljen: {out_cm}")

    print(f"[INFO] Accuracy={acc:.4f}, BalancedAcc={bacc:.4f}, Macro-F1={mf1:.4f}")

    print(f"\nGotovo za {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
