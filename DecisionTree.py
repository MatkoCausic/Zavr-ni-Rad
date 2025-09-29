import os
import glob
import time
from typing import List, Tuple

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

directory_path = r"C:\Users\Matko\Desktop\Faks Shit\Završni Rad\Datasets\TrafficLabelling"
DATA_GLOB_PATTERN = os.path.join(directory_path, "*.csv")

LABEL_COL = "Label"
COLUMNS_TO_DROP = [
    "Flow ID", "Source IP", "Destination IP", "Timestamp",
    " Src IP", " Dst IP", " Timestamp", " Source IP", " Destination IP",
]

TUNE_ON_SAMPLE: bool = True
MAX_SAMPLE_SIZE: int = 200_000
CV_FOLDS: int = 3
N_ITER_RANDOM_SEARCH: int = 60
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20


def robust_read_csv(path: str) -> pd.DataFrame:
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
    for enc in encodings:
        try:
            df = pd.read_csv(path, low_memory=False, encoding=enc)
            print(f"[OK] {os.path.basename(path)} (encoding={enc})")
            return df
        except UnicodeDecodeError:
            print(f"[WARN] UnicodeDecodeError (encoding={enc}) za {os.path.basename(path)}; pokušavam sljedeći…")
        except Exception as e:
            print(f"[WARN] Problem pri čitanju ({enc}) {os.path.basename(path)}: {e}; pokušavam sljedeći…")
    print(f"[FALLBACK] engine='python', on_bad_lines='skip', encoding='latin1' za {os.path.basename(path)}")
    return pd.read_csv(path, low_memory=False, encoding="latin1", engine="python", on_bad_lines="skip")


def load_and_concat_csvs(pattern: str) -> pd.DataFrame:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"Nema CSV-ova za pattern: {pattern}")
    print(f"Pronađeno CSV-ova: {len(paths)}")

    dfs: List[pd.DataFrame] = []
    for p in paths:
        print(f"Učitavam: {p}")
        df = robust_read_csv(p)
        dfs.append(df)
    data = pd.concat(dfs, axis=0, ignore_index=True)
    return data


def clean_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, LabelEncoder]:
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]

    if LABEL_COL not in df.columns:
        raise KeyError(f"Stupac za labelu '{LABEL_COL}' nije pronađen u podacima.")

    lbl_str = df[LABEL_COL].astype(str).str.strip().str.lower()
    mask_valid = df[LABEL_COL].notna() & lbl_str.ne("nan") & lbl_str.ne("") & lbl_str.ne("none")
    dropped = len(df) - int(mask_valid.sum())
    if dropped > 0:
        print(f"Uklonjeno redova bez valjane labele: {dropped}")
    df = df[mask_valid].copy()

    df = df.replace([np.inf, -np.inf], np.nan)

    drop_cols = [c for c in COLUMNS_TO_DROP if c.strip() in df.columns]
    if drop_cols:
        print(f"Brisanje ne-numeričkih/ID stupaca: {drop_cols}")
        df = df.drop(columns=drop_cols, errors='ignore')

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    non_num = [c for c in df.columns if c not in num_cols + [LABEL_COL]]
    for c in non_num:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    na_before = int(df[num_cols].isna().sum().sum())
    means = df[num_cols].mean()
    df[num_cols] = df[num_cols].fillna(means)
    na_after = int(df[num_cols].isna().sum().sum())
    print(f"NaN u značajkama prije/poslije popunjavanja MEAN-om: {na_before} -> {na_after}")

    df[num_cols] = df[num_cols].astype(np.float32)

    le = LabelEncoder()
    y = le.fit_transform(df[LABEL_COL].astype(str))

    X = df[num_cols].copy()
    return X, pd.Series(y, name="y"), le


def stratified_sample(X: pd.DataFrame, y: pd.Series, max_total: int, random_state: int) -> Tuple[pd.DataFrame, pd.Series]:
    if len(y) <= max_total:
        return X, y
    classes, counts = np.unique(y, return_counts=True)
    ratios = counts / counts.sum()
    per_class = np.maximum(1, (ratios * max_total).astype(int))

    idx_list = []
    rng = np.random.default_rng(random_state)
    for cls, k in zip(classes, per_class):
        cls_idx = np.flatnonzero(y.values == cls)
        chosen = cls_idx if k >= len(cls_idx) else rng.choice(cls_idx, size=k, replace=False)
        idx_list.append(chosen)
    idx = np.concatenate(idx_list)
    rng.shuffle(idx)
    return X.iloc[idx], y.iloc[idx]

if __name__ == "__main__":
    np.random.seed(RANDOM_STATE)
    start_time = time.time()

    try:
        print("Skripta za Decision Tree (tuning) je započela…")
        print(f"Tražim CSV-ove: {DATA_GLOB_PATTERN}")
        df = load_and_concat_csvs(DATA_GLOB_PATTERN)
        print(f"Ukupno učitano: {df.shape[0]:,} redaka, {df.shape[1]} stupaca")

        X, y, le = clean_dataframe(df)
        del df
        print(f"Značajki za učenje: {X.shape[1]}, primjeraka: {X.shape[0]:,}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )
        print(f"Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,} | Broj klasa: {len(le.classes_)}")

        best_params = None
        if TUNE_ON_SAMPLE:
            print("\nPriprema stratificiranog uzorka za tuning…")
            X_tune, y_tune = stratified_sample(X_train, y_train, MAX_SAMPLE_SIZE, RANDOM_STATE)
            print(f"Tuning uzorak: {X_tune.shape[0]:,} redaka")

            base = DecisionTreeClassifier(random_state=RANDOM_STATE)
            param_distributions = {
                "criterion": ["gini", "entropy"],
                "max_depth": [None, 10, 20, 30, 40, 60],
                "min_samples_split": [2, 5, 10, 25, 50, 100],
                "min_samples_leaf": [1, 2, 5, 10, 20, 50],
                "max_features": [None, "sqrt", "log2"],
                "class_weight": [None, "balanced"],
                "ccp_alpha": [0.0, 1e-6, 1e-5, 1e-4, 1e-3],
            }

            cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
            search = RandomizedSearchCV(
                estimator=base,
                param_distributions=param_distributions,
                n_iter=N_ITER_RANDOM_SEARCH,
                scoring="f1_macro",
                n_jobs=-1,
                cv=cv,
                random_state=RANDOM_STATE,
                verbose=1,
            )
            t0 = time.time()
            search.fit(X_tune, y_tune)
            print(f"Najbolji parametri (f1_macro, CV={CV_FOLDS}): {search.best_params_}")
            print(f"Vrijeme tuninga: {(time.time()-t0)/60:.2f} min")
            best_params = search.best_params_
        else:
            print("Preskačem tuning, koristim razumne zadane postavke…")
            best_params = {
                "criterion": "gini",
                "max_depth": 30,
                "min_samples_split": 10,
                "min_samples_leaf": 5,
                "max_features": None,
                "class_weight": "balanced",
                "ccp_alpha": 0.0,
            }

        print("\nTreniram finalni DecisionTreeClassifier na punom train skupu…")
        final_params = {"random_state": RANDOM_STATE}
        final_params.update(best_params)
        clf = DecisionTreeClassifier(**final_params)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        f1m = f1_score(y_test, y_pred, average="macro")

        print("\n--- REZULTATI EVALUACIJE (Decision Tree — tuned, mean-impute) ---")
        print(f"Accuracy:          {acc*100:.4f}%")
        print(f"Balanced accuracy: {bal_acc*100:.4f}%")
        print(f"F1 (macro):        {f1m:.4f}")

        y_test_labels = le.inverse_transform(y_test)
        y_pred_labels = le.inverse_transform(y_pred)
        labels_order = np.unique(np.concatenate([y_test_labels, y_pred_labels]))
        print("\nDetaljan izvještaj klasifikacije:")
        print(classification_report(y_test_labels, y_pred_labels, labels=labels_order, digits=4, zero_division=0))

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        out_dir = "viz_dt"
        os.makedirs(out_dir, exist_ok=True)

        report = classification_report(
            y_test, y_pred,
            target_names=le.classes_,
            output_dict=True,
            zero_division=0
        )
        df_report = pd.DataFrame(report).transpose().reset_index().rename(columns={'index': 'class'})
        csv_path = os.path.join(out_dir, "dt_classification_report.csv")
        df_report.to_csv(csv_path, index=False)
        print(f"[OK] CSV spremljen: {csv_path}")

        df_classes = df_report[~df_report['class'].isin(['accuracy','macro avg','weighted avg'])].copy()
        df_top = df_classes.sort_values('support', ascending=False).head(12)

        def barh_metric(metric_name):
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(df_top['class'], df_top[metric_name])
            ax.set_xlabel(metric_name.title())
            ax.set_ylabel("Klasa (top-12 po supportu)")
            ax.set_xlim(0, 1)
            ax.invert_yaxis()
            ax.set_title(f"Decision Tree — {metric_name.title()} po klasama (top-12)")
            plt.tight_layout()
            out = os.path.join(out_dir, f"dt_top12_{metric_name}.png")
            plt.savefig(out, dpi=150)
            plt.close(fig)
            print(f"[OK] Graf spremljen: {out}")

        for m in ['precision', 'recall', 'f1-score']:
            barh_metric(m)

        top_classes = df_top['class'].tolist()
        class_names = np.array(le.classes_)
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
        ax.set_title("Decision Tree — Normalizirana konfuzijska matrica (top-12)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                if val > 0.01:
                    ax.text(j, i, f"{val:.2f}", ha='center', va='center', fontsize=7)

        plt.tight_layout()
        out_cm = os.path.join(out_dir, "dt_confusion_top12_norm.png")
        plt.savefig(out_cm, dpi=150)
        plt.close(fig)
        print(f"[OK] Graf spremljen: {out_cm}")

        if hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
            feat_names = X_train.columns.to_numpy()
            top_idx = np.argsort(importances)[::-1][:20]
            df_imp = pd.DataFrame({
                "feature": feat_names[top_idx],
                "importance": importances[top_idx]
            })
            csv_imp = os.path.join(out_dir, "dt_feature_importances_top20.csv")
            df_imp.to_csv(csv_imp, index=False)
            print(f"[OK] CSV feature importances: {csv_imp}")

            fig, ax = plt.subplots(figsize=(11, 6))
            ax.barh(df_imp["feature"], df_imp["importance"])
            ax.invert_yaxis()
            ax.set_xlabel("Importance")
            ax.set_title("Decision Tree — Top 20 feature importances")
            plt.tight_layout()
            out_imp = os.path.join(out_dir, "dt_feature_importances_top20.png")
            plt.savefig(out_imp, dpi=150)
            plt.close(fig)
            print(f"[OK] Graf feature importances: {out_imp}")

    except Exception as e:
        print(f"Dogodila se neočekivana greška: {e}")
        raise
    finally:
        print(f"\nUkupno vrijeme izvođenja skripte: {(time.time() - start_time)/60:.2f} minuta.")
