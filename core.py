"""Inti CardioPredict: konfigurasi, preprocessing, model, dan validasi (tanpa Streamlit)."""
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import mutual_info_score
from sklearn.neighbors import NearestNeighbors
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# =============================================================================
# KONFIGURASI
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "cardio_train.csv"
MODEL_PATH = BASE_DIR / "models" / "svm_model.pkl"
ANALYSIS_PATH = BASE_DIR / "models" / "analysis.json"

TARGET = "cardio"
FEATURES = ["age", "gender", "height", "weight", "ap_hi", "ap_lo",
            "cholesterol", "gluc", "smoke", "alco", "active"]
RANDOM_STATE = 42
TEST_SIZE = 0.20
MODEL_SIGNATURE = "v2-smote-ig-rbf-C1.0-gscale-sigmoidcv3"  # ubah jika konfigurasi berubah

# Rentang nilai yang dianggap masuk akal (dipakai saat pembersihan DAN validasi input)
VALID_RANGES = {
    "height": (120, 220),
    "weight": (30, 200),
    "ap_hi": (60, 250),
    "ap_lo": (30, 200),
}

# Pemetaan kategori (gender mengikuti dokumentasi dataset: 1 = perempuan, 2 = laki-laki)
GENDER = {1: "Perempuan", 2: "Laki-laki"}
LEVEL = {1: "Normal", 2: "Di atas normal", 3: "Tinggi"}
SMOKE = {0: "Tidak merokok", 1: "Merokok"}
ALCO = {0: "Tidak", 1: "Ya"}
ACTIVE = {0: "Tidak aktif", 1: "Aktif"}
CLASS = {0: "Kelas 0 (negatif)", 1: "Kelas 1 (positif)"}

ATTRIBUTES = [
    ("id", "Identitas data pasien (tidak dipakai sebagai fitur)"),
    ("age", "Usia; data asli dalam hari, diubah menjadi tahun"),
    ("gender", "Jenis kelamin: 1 = perempuan, 2 = laki-laki"),
    ("height", "Tinggi badan (cm)"),
    ("weight", "Berat badan (kg)"),
    ("ap_hi", "Tekanan darah sistolik (mmHg)"),
    ("ap_lo", "Tekanan darah diastolik (mmHg)"),
    ("cholesterol", "Kolesterol: 1 = normal, 2 = di atas normal, 3 = tinggi"),
    ("gluc", "Glukosa: 1 = normal, 2 = di atas normal, 3 = tinggi"),
    ("smoke", "Merokok: 0 = tidak, 1 = ya"),
    ("alco", "Konsumsi alkohol: 0 = tidak, 1 = ya"),
    ("active", "Aktivitas fisik: 0 = tidak aktif, 1 = aktif"),
    ("cardio", "Label target: 0 = kelas negatif, 1 = kelas positif"),
]

DISCLAIMER = (
    "Prediksi ini merupakan hasil klasifikasi Machine Learning berdasarkan pola pada "
    "dataset dan bukan diagnosis medis. Hasil prediksi tidak dapat menggantikan "
    "pemeriksaan, diagnosis, atau konsultasi dengan tenaga medis profesional."
)


# =============================================================================
# DATA, MODEL, DAN VALIDASI
# =============================================================================
def load_raw() -> pd.DataFrame:
    """Membaca dataset asli (pemisah titik koma) dan memeriksa kolomnya."""
    df = pd.read_csv(DATA_PATH, sep=";")
    missing = set(FEATURES + ["id", TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Kolom tidak ditemukan pada dataset: {sorted(missing)}")
    return df


def clean_data(raw: pd.DataFrame):
    """Pembersihan berbasis aturan tetap (tidak belajar dari data, jadi bebas leakage).

    1. Hapus kolom id.
    2. Hapus baris yang identik pada seluruh fitur dan target.
    3. Ubah usia hari -> tahun.
    4. Nilai tidak wajar dijadikan kosong (NaN); barisnya TIDAK dihapus.
       Pengisian median dilakukan di dalam Pipeline (dipelajari dari data training).
    """
    df = raw.drop(columns="id")
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    df["age"] = df["age"] / 365.25
    df = df.astype({c: "float64" for c in VALID_RANGES})

    report = []
    # Pemeriksaan urutan tekanan darah memakai nilai asli, sebelum ada yang dikosongkan
    swapped = df["ap_hi"] <= df["ap_lo"]
    for col, (low, high) in VALID_RANGES.items():
        bad = ~df[col].between(low, high) & df[col].notna()
        report.append((col, f"di luar {low} - {high}", int(bad.sum())))
        df.loc[bad, col] = np.nan
    pair = swapped & df["ap_hi"].notna() & df["ap_lo"].notna()
    report.append(("ap_hi & ap_lo", "sistolik <= diastolik (rentang masing-masing valid)", int(pair.sum())))
    df.loc[pair, ["ap_hi", "ap_lo"]] = np.nan

    # Kategori di luar kode resmi juga ditandai
    allowed = {"gender": GENDER, "cholesterol": LEVEL, "gluc": LEVEL,
               "smoke": SMOKE, "alco": ALCO, "active": ACTIVE}
    for col, mapping in allowed.items():
        bad = ~df[col].isin(list(mapping))
        report.append((col, "kode kategori tidak dikenal", int(bad.sum())))
        if bad.any():
            df[col] = df[col].where(~bad)

    summary = pd.DataFrame(report, columns=["Kolom", "Aturan", "Jumlah nilai ditandai"])
    return df, summary, n_dup


def split_data(df: pd.DataFrame):
    """Pembagian 80:20 terstratifikasi."""
    return train_test_split(df[FEATURES], df[TARGET], test_size=TEST_SIZE,
                            stratify=df[TARGET], random_state=RANDOM_STATE)


# =============================================================================
# MODEL SVM
# =============================================================================
# Kolom bertipe kategori: pada SMOTE nilainya tidak boleh diinterpolasi
CATEGORICAL = ["gender", "cholesterol", "gluc", "smoke", "alco", "active"]
SMOTE_K = 5          # jumlah tetangga terdekat pada SMOTE
IG_BINS = 10         # jumlah kelompok kuantil untuk fitur numerik saat menghitung information gain
IG_K = 5             # jumlah fitur terpilih: k terkecil yang accuracy CV-nya <= 0,2 poin di bawah terbaik (analysis.py)


def _mode(values):
    """Nilai yang paling sering muncul (bila seri, nilai terkecil)."""
    unique, counts = np.unique(values, return_counts=True)
    return unique[np.argmax(counts)]


def smote(Z, y, categorical_idx, k=SMOTE_K, random_state=RANDOM_STATE):
    """SMOTE untuk kelas biner (sampling_strategy='auto': kelas minoritas dinaikkan sampai sama banyak).

    Data sintetis dibuat dari satu data minoritas dan salah satu dari k tetangga terdekatnya:
    - fitur numerik: titik acak pada garis lurus antara keduanya;
    - fitur kategori (varian SMOTE-NC): nilai yang paling sering muncul pada para tetangga,
      sehingga tidak muncul kategori palsu seperti 1,37.
    Hanya boleh dipanggil dengan data training.
    Mengembalikan (Z_baru, y_baru, jumlah_sintetis).
    """
    Z, y = np.asarray(Z, dtype=float), np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        raise ValueError("SMOTE di sini hanya mendukung dua kelas.")
    minority, n_new = classes[np.argmin(counts)], int(abs(counts[0] - counts[1]))
    if n_new == 0:
        return Z.copy(), y.copy(), 0
    Zm = Z[y == minority]
    if len(Zm) <= k:
        raise ValueError(f"Data kelas minoritas ({len(Zm)}) harus lebih banyak daripada k ({k}).")
    neighbors = NearestNeighbors(n_neighbors=k + 1).fit(Zm).kneighbors(Zm, return_distance=False)[:, 1:]
    rng = np.random.default_rng(random_state)
    base = rng.integers(0, len(Zm), n_new)
    pick = neighbors[base, rng.integers(0, k, n_new)]
    gap = rng.random((n_new, 1))
    synthetic = Zm[base] + gap * (Zm[pick] - Zm[base])
    for j in categorical_idx:  # modus nilai di antara para tetangga
        votes = Zm[neighbors[base], j]
        synthetic[:, j] = [_mode(row) for row in votes]
    return np.vstack([Z, synthetic]), np.concatenate([y, np.full(n_new, minority)]), n_new


def information_gain(Z, y, categorical_idx, bins=IG_BINS):
    """Information gain tiap fitur terhadap kelas, dalam bit: IG = H(kelas) - H(kelas | fitur).

    Fitur numerik dikelompokkan dulu menjadi `bins` kelompok kuantil; fitur kategori dipakai apa adanya.
    """
    Z, y = np.asarray(Z, dtype=float), np.asarray(y)
    gains = []
    for j in range(Z.shape[1]):
        col = Z[:, j]
        if j in categorical_idx:
            codes = np.unique(col, return_inverse=True)[1]
        else:
            edges = np.unique(np.quantile(col, np.linspace(0, 1, bins + 1)[1:-1]))
            codes = np.searchsorted(edges, col, side="right")
        gains.append(mutual_info_score(y, codes) / np.log(2))
    return np.array(gains)


class CardioModel:
    """Pipeline lengkap: imputasi -> scaling -> SMOTE -> seleksi information gain -> SVM RBF.

    Hanya `fit` yang melihat data training. SMOTE dan seleksi fitur dilakukan di dalam `fit`,
    sehingga data testing dan data prediksi hanya melewati `transform` yang memakai parameter
    (median, rata-rata, simpangan baku, kolom terpilih) hasil training.
    """

    def __init__(self, n_features=IG_K, use_smote=True, calibrate=True, C=1.0, gamma="scale"):
        self.n_features, self.use_smote, self.calibrate, self.C, self.gamma = n_features, use_smote, calibrate, C, gamma

    def fit(self, X, y):
        X = pd.DataFrame(X)[FEATURES]
        self.features_ = list(X.columns)
        cat_idx = [self.features_.index(c) for c in CATEGORICAL]
        self.imputer_ = SimpleImputer(strategy="median").fit(X)
        self.scaler_ = StandardScaler().fit(self.imputer_.transform(X))
        Z = self.scaler_.transform(self.imputer_.transform(X))
        y = np.asarray(y)
        self.counts_before_ = {int(c): int(n) for c, n in zip(*np.unique(y, return_counts=True))}
        if self.use_smote:
            Z, y, self.n_synthetic_ = smote(Z, y, cat_idx)
        else:
            self.n_synthetic_ = 0
        self.counts_after_ = {int(c): int(n) for c, n in zip(*np.unique(y, return_counts=True))}
        self.gain_ = information_gain(Z, y, cat_idx)
        order = np.argsort(-self.gain_, kind="stable")
        self.selected_idx_ = sorted(order[:self.n_features].tolist())
        self.selected_ = [self.features_[i] for i in self.selected_idx_]
        self.n_train_resampled_ = len(y)
        svc = SVC(kernel="rbf", C=self.C, gamma=self.gamma, cache_size=1000, random_state=RANDOM_STATE)
        if self.calibrate:  # pengganti resmi SVC(probability=True) yang deprecated sejak scikit-learn 1.9
            svc = CalibratedClassifierCV(svc, method="sigmoid", cv=3, ensemble=False)
        self.svm_ = svc.fit(Z[:, self.selected_idx_], y)
        self.classes_ = self.svm_.classes_
        return self

    def transform(self, X):
        """Tahap 7: data testing/prediksi memakai imputer, scaler, dan kolom terpilih dari training."""
        X = pd.DataFrame(X)[self.features_]
        return self.scaler_.transform(self.imputer_.transform(X))[:, self.selected_idx_]

    def predict(self, X):
        return self.svm_.predict(self.transform(X))

    def predict_proba(self, X):
        return self.svm_.predict_proba(self.transform(X))

    def decision_function(self, X):
        return self.svm_.decision_function(self.transform(X))

    def gain_table(self) -> pd.DataFrame:
        table = pd.DataFrame({"Fitur": self.features_, "Information gain (bit)": self.gain_})
        table["Terpilih"] = table["Fitur"].isin(self.selected_)
        return table.sort_values("Information gain (bit)", ascending=False).reset_index(drop=True)


def model_meta() -> dict:
    return {
        "sklearn": sklearn.__version__,
        "data_md5": hashlib.md5(DATA_PATH.read_bytes()).hexdigest(),
        "signature": MODEL_SIGNATURE,
    }


def get_model():
    """Memuat model tersimpan bila cocok; jika tidak, melatih ulang pada data training."""
    meta = model_meta()
    if MODEL_PATH.exists():
        try:
            saved = joblib.load(MODEL_PATH)
            if saved["meta"] == meta:
                return saved["model"]
        except Exception:  # file rusak / versi library berbeda -> latih ulang
            pass

    X_train, _, y_train, _ = split_data(clean_data(load_raw())[0])
    model = CardioModel().fit(X_train, y_train)  # data testing tidak disentuh
    try:
        MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump({"meta": meta, "model": model}, MODEL_PATH, compress=3)
    except OSError:
        pass  # folder hanya-baca: model tetap tersimpan di cache memori
    return model


def validate_input(values: dict):
    """Validasi kelengkapan dan kewajaran input (bukan penilaian medis)."""
    errors = [f"{name} belum diisi." for name, v in values.items() if v is None]
    if errors:
        return errors
    labels = {"height": "Tinggi badan (cm)", "weight": "Berat badan (kg)",
              "ap_hi": "Tekanan darah sistolik", "ap_lo": "Tekanan darah diastolik"}
    if not 18 <= values["Usia"] <= 100:
        errors.append("Usia harus berada pada rentang 18 - 100 tahun.")
    for col, (low, high) in VALID_RANGES.items():
        if not low <= values[labels[col]] <= high:
            errors.append(f"{labels[col]} harus berada pada rentang {low} - {high}.")
    if values["Tekanan darah sistolik"] <= values["Tekanan darah diastolik"]:
        errors.append("Tekanan sistolik harus lebih besar daripada diastolik. "
                      "Periksa apakah kedua nilai tertukar.")
    return errors
