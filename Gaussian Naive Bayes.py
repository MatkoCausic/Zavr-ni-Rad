import os
import glob
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import LabelEncoder, QuantileTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

directory_path = r"C:\Users\Matko\Desktop\Faks Shit\Završni Rad\Datasets\TrafficLabelling"
random_state = 42
test_size = 0.20

use_feature_selection = True
k_best = 30
subsample_qt = 50_000

use_gridsearch = True
var_smoothing_grid = [1e-3, 1e-4]
cv_folds = 2

class_priors_mode = "empirical"

stupci_za_uklanjanje = ['Flow ID', 'Source IP', 'Destination IP', 'Timestamp']

def ucitaj_spoji_csv(folder):
    traženje = os.path.join(folder, "*.csv")
    csvs = glob.glob(traženje)
    if not csvs:
        raise FileNotFoundError(f"Nisam našao CSV-ove u: {traženje}")
    print(f"Pronađeno {len(csvs)} CSV datoteka. Učitavam i spajam ...")
    dfs = []
    for i, path in enumerate(csvs, 1):
        print(f"  [{i}/{len(csvs)}] {os.path.basename(path)}")
        df_temp = pd.read_csv(path, encoding_errors='ignore', low_memory=False)
        dfs.append(df_temp)
    df = pd.concat(dfs, ignore_index=True)
    print(f"Gotovo. Dimenzije: {df.shape}")
    return df

def ocisti_i_razdvoji(df):
    df = df.copy()
    df.columns = df.columns.str.strip()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.mean(numeric_only=True), inplace=True)
    df.dropna(inplace=True)

    postojeci = [c for c in stupci_za_uklanjanje if c in df.columns]
    if postojeci:
        df.drop(columns=postojeci, inplace=True, errors='ignore')

    if 'Label' not in df.columns:
        raise ValueError("Stupac 'Label' nije pronađen!")

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    X = df[num_cols]
    y = df['Label'].astype(str)
    return X, y

if __name__ == "__main__":
    t0 = time.time()
    print("Skripta za Naive Bayes (poboljšana) je započela...")

    df = ucitaj_spoji_csv(directory_path)
    X, y = ocisti_i_razdvoji(df)
    print(f"Značajki: {X.shape[1]}, Uzoraka: {X.shape[0]}")

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=random_state, stratify=y_enc
    )
    n_classes = len(le.classes_)
    uniform_priors = np.ones(n_classes) / n_classes

    steps = [
        ("qt", QuantileTransformer(output_distribution="normal",
                                   subsample=subsample_qt,
                                   random_state=random_state)),
    ]
    if use_feature_selection:
        k_eff = min(k_best, X_train.shape[1])
        steps.append(("sel", SelectKBest(score_func=f_classif, k=k_eff)))
    steps.append(("nb", GaussianNB()))
    pipe = Pipeline(steps)

    if use_gridsearch:
        param_grid = { "nb__var_smoothing": var_smoothing_grid }
        if class_priors_mode == "uniform":
            param_grid["nb__priors"] = [uniform_priors]
        elif class_priors_mode == "both":
            param_grid["nb__priors"] = [None, uniform_priors]
        else:
            param_grid["nb__priors"] = [None]

        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        gs = GridSearchCV(
            pipe,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            verbose=1
        )
        gs.fit(X_train, y_train)
        model = gs.best_estimator_
        print(f"\nNajbolji parametri: {gs.best_params_}")
    else:
        model = pipe
        model.set_params(nb__var_smoothing=1e-3)
        if class_priors_mode == "uniform":
            model.set_params(nb__priors=uniform_priors)
        else:
            model.set_params(nb__priors=None)
        model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    y_test_labels = le.inverse_transform(y_test)
    y_pred_labels = le.inverse_transform(y_pred)
    sve_labele = np.unique(np.concatenate((y_test_labels, y_pred_labels)))

    print("\n--- REZULTATI EVALUACIJE (Gaussian Naive Bayes) ---")
    print(f"Točnost (Accuracy): {acc * 100:.4f}%\n")
    print("Detaljan izvještaj klasifikacije:")
    print(classification_report(y_test_labels, y_pred_labels, labels=sve_labele, digits=4, zero_division=0))

    t1 = time.time()
    print(f"\nUkupno vrijeme izvođenja: {(t1 - t0)/60:.2f} minuta.")

    print("\n[Sažetak postavki]")
    print(f"- use_feature_selection = {use_feature_selection}, k_best = {k_best if use_feature_selection else 'N/A'}")
    print(f"- use_gridsearch = {use_gridsearch}, var_smoothing_grid = {var_smoothing_grid}, cv_folds = {cv_folds}")
    print(f"- class_priors_mode = {class_priors_mode}")
    print(f"- QuantileTransformer subsample = {subsample_qt}")
