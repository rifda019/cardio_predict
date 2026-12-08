"""Analisis pendukung (butuh waktu lama), hasilnya disimpan ke models/analysis.json.

Jalankan sekali:  python analysis.py
Aturan: pemilihan (jumlah fitur, parameter) hanya memakai data training. Data testing hanya dipakai
untuk MELAPORKAN perbandingan, bukan untuk memilih apa pun. Model utama tidak diubah oleh file ini.
"""
import json
import time
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import core

warnings.filterwarnings("ignore")
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
SUBSET = 10000


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def scores(model, X, y):
    """Metrik pada data (kelas 1 = positif). ROC-AUC dari skor keputusan SVM."""
    pred = model.predict(X)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, model.decision_function(X))}


def prepared(estimator):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


def fit_variant(name, kwargs, X_fit, y_fit, X_eval, y_eval):
    m = core.CardioModel(calibrate=False, **kwargs).fit(X_fit, y_fit)
    return name, {**scores(m, X_eval, y_eval), "n_train": m.n_train_resampled_, "n_synthetic": m.n_synthetic_,
                  "selected": m.selected_}


def fit_fold(train_idx, val_idx, X, y):
    m = core.CardioModel(calibrate=False).fit(X.iloc[train_idx], y.iloc[train_idx])
    return scores(m, X.iloc[val_idx], y.iloc[val_idx])


def main():
    X_train, X_test, y_train, y_test = core.split_data(core.clean_data(core.load_raw())[0])
    model = core.get_model()
    result = {"meta": core.model_meta()}

    log("Akurasi training vs testing (model utama)")
    result["fit"] = {"train": float(accuracy_score(y_train, model.predict(X_train))),
                     "test": float(accuracy_score(y_test, model.predict(X_test)))}

    log("Pengaruh fitur (permutation importance, model utama)")
    Xs, _, ys, _ = train_test_split(X_test, y_test, train_size=2000, stratify=y_test, random_state=42)
    rng, base = np.random.default_rng(42), accuracy_score(ys, model.predict(Xs))
    values = {}
    for f in core.FEATURES:
        drops = []
        for _ in range(5):
            shuffled = Xs.copy()
            shuffled[f] = rng.permutation(shuffled[f].to_numpy())
            drops.append(base - accuracy_score(ys, model.predict(shuffled)))
        values[f] = [float(np.mean(drops)), float(np.std(drops))]
    result["importance"] = {"n": len(Xs), "repeats": 5, "values": values, "selected": model.selected_}

    log("Memilih jumlah fitur (CV 3-fold, data training, SMOTE dan IG di dalam tiap fold)")
    Xa, _, ya, _ = train_test_split(X_train, y_train, train_size=SUBSET, stratify=y_train, random_state=42)
    folds3 = StratifiedKFold(3, shuffle=True, random_state=42)
    curve = {}
    for k in range(3, len(core.FEATURES) + 1):
        accs = [accuracy_score(ya.iloc[b], core.CardioModel(n_features=k, calibrate=False)
                               .fit(Xa.iloc[a], ya.iloc[a]).predict(Xa.iloc[b])) for a, b in folds3.split(Xa, ya)]
        curve[k] = [float(np.mean(accs)), float(np.std(accs))]
        log(f"  k={k}: {curve[k][0]:.4f}")
    best = max(v[0] for v in curve.values())
    chosen = min(k for k, v in curve.items() if v[0] >= best - 0.002)
    result["k_curve"] = {"n": SUBSET, "folds": 3, "tolerance": 0.002, "values": {str(k): v for k, v in curve.items()},
                         "chosen": chosen, "used": core.IG_K}
    if chosen != core.IG_K:
        log(f"PERINGATAN: aturan memilih k={chosen}, tetapi core.IG_K={core.IG_K}. Sesuaikan lalu latih ulang.")
    core.ANALYSIS_PATH.write_text(json.dumps(result, indent=1))

    log("Ablasi pada data testing (SVM tanpa kalibrasi, data training penuh)")
    variants = {
        "Tanpa SMOTE, semua fitur": dict(use_smote=False, n_features=11),
        "SMOTE saja": dict(use_smote=True, n_features=11),
        "Seleksi IG saja": dict(use_smote=False, n_features=core.IG_K),
        "SMOTE + seleksi IG (model utama)": dict(use_smote=True, n_features=core.IG_K),
    }
    out = Parallel(n_jobs=2)(delayed(fit_variant)(n, kw, X_train, y_train, X_test, y_test)
                             for n, kw in variants.items())
    result["ablation"] = dict(out)
    core.ANALYSIS_PATH.write_text(json.dumps(result, indent=1))

    log("Simulasi data timpang (kelas 1 hanya 20% dari kelas 0 pada data training)")
    pos = y_train[y_train == 1].sample(frac=.2 * (y_train == 0).sum() / (y_train == 1).sum(), random_state=42)
    keep = y_train.index[(y_train == 0)].union(pos.index)
    Xi, yi = X_train.loc[keep], y_train.loc[keep]
    out = Parallel(n_jobs=2)(delayed(fit_variant)(n, kw, Xi, yi, X_test, y_test) for n, kw in {
        "Tanpa SMOTE": dict(use_smote=False, n_features=11), "Dengan SMOTE": dict(use_smote=True, n_features=11)}.items())
    result["imbalance"] = {"counts": {int(c): int(n) for c, n in yi.value_counts().items()}, "models": dict(out)}
    core.ANALYSIS_PATH.write_text(json.dumps(result, indent=1))

    log("Perbandingan algoritma lain (sampel data training, 3-fold)")
    comparison = {}
    for name, est in {"Tebakan mayoritas": DummyClassifier(), "Regresi Logistik": LogisticRegression(max_iter=1000),
                      "SVM Linear": SVC(kernel="linear", cache_size=1000),
                      "SVM Polynomial": SVC(kernel="poly", cache_size=1000),
                      "SVM RBF": SVC(kernel="rbf", cache_size=1000)}.items():
        s = cross_validate(prepared(est), Xa, ya, cv=folds3, scoring=METRICS, n_jobs=2)
        comparison[name] = {m: [float(s[f"test_{m}"].mean()), float(s[f"test_{m}"].std())] for m in METRICS}
    result["comparison"] = {"n": SUBSET, "folds": 3, "models": comparison}

    log("Uji parameter C dan gamma (sampel data training, 3-fold, tanpa SMOTE/IG)")
    result["grid"] = []
    for C in (0.1, 1.0, 10.0):
        for gamma in (0.01, "scale", 0.5):
            s = cross_validate(prepared(SVC(C=C, gamma=gamma, cache_size=1000)), Xa, ya, cv=folds3,
                               scoring="accuracy", n_jobs=2)
            result["grid"].append({"C": C, "gamma": str(gamma), "accuracy": float(s["test_score"].mean())})
    core.ANALYSIS_PATH.write_text(json.dumps(result, indent=1))

    log("Cross validation 5-fold pada seluruh data training (pipeline lengkap di dalam tiap fold)")
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X_train, y_train))
    out = Parallel(n_jobs=2)(delayed(fit_fold)(a, b, X_train, y_train) for a, b in folds)
    result["cv"] = {"folds": {m: [float(o[m]) for o in out] for m in METRICS}, "calibrated": False}
    core.ANALYSIS_PATH.write_text(json.dumps(result, indent=1))
    log("Selesai")


if __name__ == "__main__":
    main()
