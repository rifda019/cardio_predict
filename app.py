import html as htmllib
import json

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, classification_report, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.preprocessing import StandardScaler

import charts
import core
import ui
from core import (ACTIVE, ALCO, ATTRIBUTES, CLASS, DISCLAIMER, FEATURES, GENDER, LEVEL, SMOKE, TARGET,
                  VALID_RANGES)

ASSETS = core.BASE_DIR / "assets"
FEATURE_NAMES = {"age": "Usia", "gender": "Jenis kelamin", "height": "Tinggi badan", "weight": "Berat badan",
                 "ap_hi": "Tekanan sistolik", "ap_lo": "Tekanan diastolik", "cholesterol": "Kolesterol",
                 "gluc": "Glukosa", "smoke": "Merokok", "alco": "Alkohol", "active": "Aktivitas fisik"}
METRIC_NAMES = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-Score",
                "roc_auc": "ROC-AUC"}
RESULT_TEXT = {
    0: "Model mengklasifikasikan data yang dimasukkan ke dalam kategori tidak terindikasi "
       "penyakit kardiovaskular berdasarkan pola yang dipelajari dari dataset.",
    1: "Model mengklasifikasikan data yang dimasukkan ke dalam kategori terindikasi kemungkinan "
       "penyakit kardiovaskular berdasarkan pola yang dipelajari dari dataset.",
}
# Contoh fiktif untuk demonstrasi (bukan data pasien tertentu)
EXAMPLES = {
    "A": dict(f_age=45.0, f_gender=1, f_height=165.0, f_weight=60.0, f_ap_hi=115.0, f_ap_lo=75.0,
              f_chol=1, f_gluc=1, f_smoke=0, f_alco=0, f_active=1),
    "B": dict(f_age=61.0, f_gender=2, f_height=170.0, f_weight=95.0, f_ap_hi=165.0, f_ap_lo=100.0,
              f_chol=3, f_gluc=2, f_smoke=1, f_alco=0, f_active=0),
}

# =============================================================================
# CACHE
# =============================================================================
@st.cache_data(show_spinner="Membaca dataset...")
def load_raw():
    return core.load_raw()


@st.cache_data(show_spinner="Melakukan preprocessing...")
def get_clean():
    return core.clean_data(load_raw())


@st.cache_resource(show_spinner=False)
def get_model():
    return core.get_model()


def load_model_with_spinner():
    with st.spinner("Menyiapkan model SVM. Pelatihan pertama kali dapat memakan waktu beberapa menit, "
                    "setelah itu model dimuat otomatis."):
        return get_model()


@st.cache_data(show_spinner=False)
def evaluate_model():
    """Seluruh metrik dihitung dari keluaran model pada data testing."""
    model = load_model_with_spinner()
    X_train, X_test, y_train, y_test = core.split_data(get_clean()[0])
    with st.spinner("Mengevaluasi model pada data testing..."):
        proba = model.predict_proba(X_test)
    # Sama dengan model.predict: kelas dengan probabilitas terbesar
    pred = model.classes_[np.argmax(proba, axis=1)]
    p1 = proba[:, 1]
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    frac, mean_pred = calibration_curve(y_test, p1, n_bins=10)
    fpr, tpr, _ = roc_curve(y_test, p1)
    prec, rec, _ = precision_recall_curve(y_test, p1)
    return {
        "n_train": len(X_train), "n_test": len(X_test),
        "train_counts": y_train.value_counts().sort_index().tolist(),
        "test_counts": y_test.value_counts().sort_index().tolist(),
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "specificity": tn / (tn + fp), "npv": tn / (tn + fn),
        "balanced": balanced_accuracy_score(y_test, pred),
        "auc": roc_auc_score(y_test, p1), "ap": average_precision_score(y_test, p1),
        "brier": brier_score_loss(y_test, p1), "baseline": y_test.value_counts(normalize=True).max(),
        "cm": cm, "roc": (fpr, tpr), "pr": (rec, prec), "calibration": (mean_pred, frac),
        "p1": p1, "y_test": y_test.to_numpy(), "pred": np.asarray(pred), "test_index": y_test.index.to_numpy(),
        "report": classification_report(y_test, pred, labels=[0, 1], output_dict=True,
                                        target_names=[CLASS[0], CLASS[1]], zero_division=0),
    }


@st.cache_data(show_spinner=False)
def smote_demo():
    """Mengulang SMOTE pada data training (deterministik, sama dengan saat pelatihan) untuk ditampilkan."""
    model = get_model()
    X_train, _, y_train, _ = core.split_data(get_clean()[0])
    Z = model.scaler_.transform(model.imputer_.transform(X_train[FEATURES]))
    cat = [FEATURES.index(c) for c in core.CATEGORICAL]
    Zr, yr, n = core.smote(Z, y_train.to_numpy(), cat)
    frame = pd.DataFrame(model.scaler_.inverse_transform(Zr[len(Z):]), columns=FEATURES)
    frame["cardio"] = yr[len(Z):]
    valid = all(np.allclose(frame[c], frame[c].round()) for c in core.CATEGORICAL)
    return frame, n, valid


def load_analysis():
    """Hasil analysis.py; hanya dipakai bila cocok dengan data, library, dan konfigurasi saat ini."""
    try:
        result = json.loads(core.ANALYSIS_PATH.read_text())
        return result if result["meta"] == core.model_meta() else None
    except (OSError, ValueError, KeyError):
        return None


# =============================================================================
# BANTUAN TAMPILAN
# =============================================================================
def show(fig, container=None):
    fig.tight_layout()
    (container or st).pyplot(fig)
    charts.plt.close(fig)


def panel(key: str):
    """Kotak putih untuk teks agar terbaca di atas background."""
    return st.container(key=f"panel_{key}")


def number(value) -> str:
    return f"{value:,}".replace(",", "\u202f")  # spasi sempit: tidak tertukar dengan titik desimal


def table(frame, **kwargs):
    st.dataframe(frame, **kwargs)


def need_analysis():
    st.info("Hasil analisis ini belum tersedia atau tidak cocok dengan data/library saat ini. "
            "Jalankan `python analysis.py` di folder project, lalu muat ulang halaman.")


def go_to(slug: str):
    st.session_state["page"] = slug


def positive_rate_text(df, col, mapping) -> str:
    rate = df.groupby(col)[TARGET].mean() * 100
    parts = [f"{name}: <b>{rate[k]:.1f}%</b>" for k, name in mapping.items() if k in rate.index]
    return ("Proporsi kelas 1 per kategori. " + ", ".join(parts) +
            ". Ini hubungan pada dataset, bukan bukti sebab-akibat.")


def age_groups(df):
    group = pd.cut(df["age"], [0, 45, 50, 55, 60, 200], right=False,
                   labels=["< 45", "45-49", "50-54", "55-59", "60+"])
    return df.groupby(group, observed=True)[TARGET].mean()


def pressure_groups(df):
    data = df.dropna(subset=["ap_hi"])
    group = pd.cut(data["ap_hi"], [0, 120, 130, 140, 160, 300], right=False,
                   labels=["< 120", "120-129", "130-139", "140-159", "160+"])
    return data.groupby(group, observed=True)[TARGET].mean()


def bmi_frame(df):
    return df.assign(bmi=df["weight"] / (df["height"] / 100) ** 2)


# =============================================================================
# 1. DASHBOARD
# =============================================================================
def page_dashboard():
    raw, (df, _, _) = load_raw(), get_clean()
    ui.hero()
    c1, c2, _ = st.columns([1, 1, 2])
    c1.button("Mulai prediksi", on_click=go_to, args=("prediksi",), type="primary", key="cta_predict")
    c2.button("Lihat alur proses", on_click=go_to, args=("metode",), key="cta_method")

    total = len(raw)
    positive = int((raw[TARGET] == 1).sum())
    ui.section("Ringkasan dataset", "database")
    ui.metric_cards([
        ("users", "Total data pasien", number(total), "Data asli"),
        ("heart-pulse", "Label cardio = 1", number(positive), "Kelas positif"),
        ("check", "Label cardio = 0", number(total - positive), "Kelas negatif"),
        ("percent", "Persentase kelas positif", f"{positive / total:.2%}", "Dari seluruh data asli"),
    ])
    ui.section("Distribusi utama", "chart")
    left, right = st.columns(2)
    show(charts.target_chart(raw), left)
    show(charts.hist_by_class(df, "age", "Distribusi Usia", "Usia (tahun)"), right)
    left, right = st.columns(2)
    show(charts.count_by_class(df, "gender", GENDER, "Distribusi Jenis Kelamin", "Jenis kelamin"), left)
    show(charts.factor_summary(df), right)

    ui.section("Rata-rata faktor numerik per kelas", "scale")
    means = df.groupby(TARGET)[["age", "height", "weight", "ap_hi", "ap_lo"]].mean().round(1)
    means.index = [CLASS[i] for i in means.index]
    means.columns = ["Usia (th)", "Tinggi (cm)", "Berat (kg)", "Sistolik", "Diastolik"]
    table(means)
    ui.explain(f"Kartu ringkasan dan grafik kelas target memakai data asli. Grafik lainnya memakai "
               f"data bersih ({number(len(df))} baris); nilai tidak wajar tidak diikutsertakan.")


# =============================================================================
# 2. DATASET
# =============================================================================
def page_dataset():
    ui.header("Dataset", "Isi, kualitas, dan arti setiap atribut data kesehatan pasien.", "database")
    raw = load_raw()
    df, _, n_dup = get_clean()
    ui.metric_cards([
        ("file", "Jumlah baris", number(raw.shape[0]), "Data asli"),
        ("columns", "Jumlah kolom", raw.shape[1], "Data asli"),
        ("question", "Missing values", number(int(raw.isna().sum().sum())), "Data asli"),
        ("copy", "Duplikat (tanpa id)", number(n_dup), f"Duplikat termasuk id: {int(raw.duplicated().sum())}"),
    ])
    tab_data, tab_info, tab_stat, tab_clean = st.tabs(
        ["Data dan filter", "Informasi kolom", "Statistik deskriptif", "Data bersih"])
    with tab_data:
        c1, c2, c3 = st.columns(3)
        label = c1.selectbox("Filter label cardio", ["Semua", 0, 1])
        gender = c2.selectbox("Filter jenis kelamin", ["Semua", 1, 2], format_func=lambda v: GENDER.get(v, v))
        search = c3.text_input("Cari berdasarkan id", placeholder="contoh: 0")
        years =raw["age"] = np.floor(raw["age"] / 365.25).astype(int)
        low, high = int(years.min()), int(years.max()) + 1
        age_range = st.slider("Rentang usia (tahun)", low, high, (low, high))
        mask = years.between(*age_range)
        if label != "Semua":
            mask &= raw[TARGET] == label
        if gender != "Semua":
            mask &= raw["gender"] == gender
        if search.strip():
            if search.strip().isdecimal():
                mask &= raw["id"] == int(search.strip())
            else:
                st.warning("id harus berupa angka bulat.")
                mask &= False
        result = raw[mask]
        limit = st.select_slider("Jumlah baris pratinjau", [10, 50, 100, 500, 1000], value=100)
        st.caption(f"{number(len(result))} baris cocok; menampilkan maksimal {limit}. "
                   "Kolom age di sini masih dalam hari.")
        if result.empty:
            st.info("Tidak ada data yang cocok. Longgarkan filter atau kosongkan pencarian id.")
        else:
            table(result.head(limit), hide_index=True)
    with tab_info:
        info = pd.DataFrame(ATTRIBUTES, columns=["Atribut", "Keterangan"])
        info["Tipe data"] = [str(raw[c].dtype) for c in info["Atribut"]]
        info["Missing"] = [int(raw[c].isna().sum()) for c in info["Atribut"]]
        info["Nilai unik"] = [int(raw[c].nunique()) for c in info["Atribut"]]
        table(info, hide_index=True)
    with tab_stat:
        ui.section("Data asli", "file")
        table(raw.describe().T.round(2))
        ui.section("Data bersih sebelum imputasi", "broom")
        table(df.describe().T.round(2))
        ui.explain("Pada data asli, nilai minimum dan maksimum tekanan darah jauh di luar batas wajar. "
                   "Setelah pembersihan, rentangnya kembali masuk akal.")
    with tab_clean:
        table(df.head(200).round(2), hide_index=True)
        st.caption("200 baris pertama data bersih. Sel kosong (None) diisi median data training di dalam Pipeline.")
        st.download_button("Unduh data bersih (CSV)", df.to_csv(index=False).encode(), "cardio_bersih.csv",
                           "text/csv", key="dl_clean")


# =============================================================================
# 3. EDA
# =============================================================================
def page_eda():
    ui.header("Exploratory Data Analysis", "Membaca pola data sebelum model dilatih.", "chart")
    df = get_clean()[0]
    tabs = st.tabs(["Target", "Usia dan antropometri", "Tekanan darah", "Kolesterol dan glukosa",
                    "Faktor risiko", "Korelasi"])
    with tabs[0]:
        left, _ = st.columns([3, 1])
        show(charts.target_chart(df), left)
        ui.explain(f"Kelas 1 mencakup {df[TARGET].mean():.2%} data bersih, sehingga kedua kelas hampir "
                   "seimbang. Accuracy layak dibaca, dan tidak diperlukan penyeimbangan kelas.")
    with tabs[1]:
        for col, title, unit in [("age", "Distribusi Usia", "Usia (tahun)"),
                                 ("weight", "Distribusi Berat Badan", "Berat badan (kg)"),
                                 ("height", "Distribusi Tinggi Badan", "Tinggi badan (cm)")]:
            show(charts.hist_by_class(df, col, title, unit))
            med = df.groupby(TARGET)[col].median()
            ui.explain(f"Median {unit.lower()}: kelas 0 = <b>{med[0]:.1f}</b>, kelas 1 = <b>{med[1]:.1f}</b>.")
        left, right = st.columns(2)
        show(charts.rate_chart(age_groups(df), "Proporsi Kelas 1 per Kelompok Usia", "Usia (tahun)"), left)
        show(charts.box_by_class(bmi_frame(df), "bmi", "Indeks Massa Tubuh per Kelas", "IMT (kg/m²)"), right)
        ui.explain("IMT dihitung dari berat dan tinggi hanya untuk analisis, <b>bukan</b> fitur model. "
                   "Kotak menunjukkan kuartil dan garis putih menunjukkan median (pencilan disembunyikan).")
    with tabs[2]:
        for col, title in [("ap_hi", "Tekanan Darah Sistolik"), ("ap_lo", "Tekanan Darah Diastolik")]:
            show(charts.hist_by_class(df, col, f"Distribusi {title}", f"{title} (mmHg)", bins=30))
            med = df.groupby(TARGET)[col].median()
            ui.explain(f"Median {title.lower()}: kelas 0 = <b>{med[0]:.0f}</b>, kelas 1 = <b>{med[1]:.0f}</b> "
                       "mmHg. Puncak tajam muncul karena nilai sering dibulatkan saat pencatatan.")
        show(charts.rate_chart(pressure_groups(df), "Proporsi Kelas 1 per Rentang Sistolik",
                               "Sistolik (mmHg)"))
        ui.explain("Rentang ini hanya pengelompokan untuk analisis, bukan kategori diagnosis.")
    with tabs[3]:
        for col, name in [("cholesterol", "Kolesterol"), ("gluc", "Glukosa")]:
            show(charts.count_by_class(df, col, LEVEL, f"Distribusi {name}", f"Kategori {name.lower()}"))
            ui.explain(positive_rate_text(df, col, LEVEL))
    with tabs[4]:
        for col, name, mapping in [("smoke", "Status Merokok", SMOKE), ("active", "Aktivitas Fisik", ACTIVE),
                                   ("alco", "Konsumsi Alkohol", ALCO),
                                   ("cholesterol", "Tingkat Kolesterol", LEVEL),
                                   ("gluc", "Tingkat Glukosa", LEVEL)]:
            show(charts.count_by_class(df, col, mapping, f"{name} dan Label Cardio", name))
            ui.explain(positive_rate_text(df, col, mapping))
    with tabs[5]:
        corr = df.corr(numeric_only=True)
        show(charts.correlation(corr))
        top = corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).head(3)
        ui.explain("Merah berarti korelasi positif, biru negatif, putih mendekati nol. Korelasi linear "
                   "terkuat dengan cardio: " + ", ".join(f"<b>{FEATURE_NAMES[k]}</b> ({v:.2f})" for k, v in top.items())
                   + ". Korelasi tidak berarti sebab-akibat.")


# =============================================================================
# 4. ALUR PROSES (SEPULUH TAHAP)
# =============================================================================
def pct_points(delta: float) -> str:
    return f"{delta * 100:+.2f} poin"


def page_method():
    ui.header("Alur Proses", "Sepuluh tahap dari dataset sampai evaluasi, dengan angka dari proses sebenarnya.", "flow")
    raw = load_raw()
    df, summary, n_dup = get_clean()
    X_train, X_test, y_train, y_test = core.split_data(df)
    model = load_model_with_spinner()
    r = evaluate_model()
    a = load_analysis()
    flagged = int(summary["Jumlah nilai ditandai"].sum())
    tabs = st.tabs(["Ringkasan", "1 Dataset", "2 Preprocessing", "3 Split data", "4 SMOTE", "5 Information Gain",
                    "6 Latih SVM", "7 Data testing", "8 Prediksi", "9 Confusion matrix", "10 Metrik"])

    with tabs[0]:
        ui.steps([
            ("database", "Dataset penyakit jantung", f"cardio_train.csv: {number(len(raw))} baris, {raw.shape[1]} kolom, "
             "target cardio."),
            ("broom", "Preprocessing", f"Hapus id dan duplikat, usia ke tahun, {number(flagged)} nilai tidak wajar dikosongkan."),
            ("split", "Split data", f"{number(len(X_train))} data training dan {number(len(X_test))} data testing (80:20, stratified)."),
            ("users", "SMOTE hanya pada data training", f"Menambah {number(model.n_synthetic_)} data sintetis; data testing tidak disentuh."),
            ("radar", "Seleksi fitur Information Gain", f"Dihitung dari data training hasil SMOTE; {len(model.selected_)} fitur terpilih."),
            ("cpu", "Melatih SVM", f"Data training hasil SMOTE dan seleksi ({number(model.n_train_resampled_)} baris x {len(model.selected_)} fitur)."),
            ("columns", "Memproses data testing", "Imputer, scaler, dan kolom terpilih yang sama dari tahap training."),
            ("heart-pulse", "Prediksi dengan SVM", f"{number(len(X_test))} data testing diprediksi; hasilnya dibandingkan dengan label asli."),
            ("target", "Confusion matrix", f"TP {number(int(r['cm'][1, 1]))}, TN {number(int(r['cm'][0, 0]))}, FP {number(int(r['cm'][0, 1]))}, FN {number(int(r['cm'][1, 0]))}."),
            ("gauge", "Accuracy, precision, recall, F1-score", f"{r['accuracy']:.2%}, {r['precision']:.2%}, {r['recall']:.2%}, {r['f1']:.2%}."),
        ])
        ui.explain("Aturan kunci: <b>fit hanya pada data training</b>. SMOTE dan seleksi fitur tidak pernah melihat "
                   "data testing, sehingga hasil evaluasi tidak bocor.")

    with tabs[1]:
        ui.metric_cards([("file", "Baris", number(len(raw)), "Data asli"), ("columns", "Kolom", raw.shape[1], "Termasuk id dan target"),
                         ("question", "Missing values", number(int(raw.isna().sum().sum())), "Data asli"),
                         ("copy", "Duplikat (tanpa id)", number(n_dup), "Dihapus pada tahap 2")])
        table(pd.DataFrame(ATTRIBUTES, columns=["Atribut", "Keterangan"]), hide_index=True)
        table(raw.head(8), hide_index=True)
        ui.explain("Dataset ini adalah data kesehatan pasien untuk klasifikasi penyakit kardiovaskular. "
                   "Label cardio: 0 = kelas negatif, 1 = kelas positif.")

    with tabs[2]:
        table(summary, hide_index=True)
        ui.explain("Aturan pembersihan bersifat tetap (tidak belajar dari data) sehingga aman dilakukan sebelum split. "
                   "Baris tidak dihapus; sel tidak wajar dikosongkan lalu diisi median <b>data training</b> pada tahap 3. "
                   "Batas kewajaran adalah aturan project, bukan standar klinis.")
        col = st.selectbox("Bandingkan sebelum dan sesudah", list(VALID_RANGES), format_func=FEATURE_NAMES.get, index=2)
        show(charts.before_after(raw.drop(columns="id"), df, col))

    with tabs[3]:
        split = pd.DataFrame({"Training": y_train.value_counts().sort_index(), "Testing": y_test.value_counts().sort_index()})
        split.index = [CLASS[i] for i in split.index]
        split.loc["Total"] = split.sum()
        table(split)
        ui.section("Parameter imputasi dan scaling (dipelajari dari data training saja)", "sliders")
        table(pd.DataFrame({"Fitur": FEATURES, "Median imputasi": model.imputer_.statistics_,
                            "Rata-rata": model.scaler_.mean_, "Simpangan baku": model.scaler_.scale_}).round(3),
              hide_index=True)
        with panel("scaling"):
            st.markdown("Pembagian memakai `train_test_split(test_size=0.2, stratify=y, random_state=42)`. "
                        "Standardisasi menyamakan skala fitur agar tidak ada fitur yang mendominasi jarak:")
            st.latex(r"z = \frac{x - \mu_{\text{training}}}{\sigma_{\text{training}}}")

    with tabs[4]:
        syn, n_syn, valid = smote_demo()
        before, after = model.counts_before_, model.counts_after_
        ui.metric_cards([("users", "Training sebelum", number(sum(before.values())), f"Kelas 0: {number(before[0])}, kelas 1: {number(before[1])}"),
                         ("copy", "Data sintetis", number(n_syn), "Ditambahkan ke kelas minoritas"),
                         ("check", "Training sesudah", number(sum(after.values())), f"Kelas 0: {number(after[0])}, kelas 1: {number(after[1])}"),
                         ("file", "Data testing", number(len(X_test)), "Tidak diubah")])
        left, right = st.columns(2)
        show(charts.smote_counts(before, after), left)
        with right:
            with panel("smote"):
                st.markdown("**Cara kerja SMOTE** (k = 5 tetangga):\n\n1. Ambil satu data kelas minoritas.\n"
                            "2. Pilih satu dari 5 tetangga terdekatnya.\n3. Buat data baru di titik acak pada garis "
                            "di antara keduanya.\n4. Ulangi sampai jumlah kedua kelas sama.\n\n"
                            "Fitur kategori memakai nilai yang paling sering muncul di antara tetangga, sehingga tidak "
                            "terbentuk kategori palsu.")
                st.latex(r"x_{\text{baru}} = x_i + \lambda\,(x_{nn} - x_i),\quad \lambda\in[0,1]")
        ui.explain(f"Data training pada dataset ini sudah hampir seimbang, jadi SMOTE hanya menambah <b>{number(n_syn)}</b> "
                   "data. Efeknya pada hasil sangat kecil; lihat simulasi data timpang pada halaman Evaluasi Model.")
        st.markdown("**Contoh data sintetis** (satuan asli, 10 baris pertama)")
        table(syn.head(10).round(2), hide_index=True)
        st.caption("Pemeriksaan: seluruh fitur kategori pada data sintetis bernilai bulat yang valid." if valid
                   else "Peringatan: ada nilai kategori yang tidak bulat pada data sintetis.")

    with tabs[5]:
        gains = model.gain_table()
        left, right = st.columns([3, 2])
        show(charts.ig_chart(gains), left)
        with right:
            with panel("ig"):
                st.markdown("**Information gain** mengukur seberapa besar ketidakpastian kelas berkurang bila nilai "
                            "fitur diketahui. Fitur numerik dikelompokkan menjadi 10 kelompok kuantil terlebih dahulu.")
                st.latex(r"IG(Y,X) = H(Y) - H(Y\mid X),\quad H(Y) = -\sum_c p_c \log_2 p_c")
                st.markdown("**Fitur terpilih:** " + ", ".join(f"**{FEATURE_NAMES[f]}**" for f in model.selected_))
        table(gains.assign(Fitur=gains["Fitur"].map(FEATURE_NAMES)).round(4), hide_index=True)
        if a and "k_curve" in a:
            kc = a["k_curve"]
            ui.section("Cara menentukan jumlah fitur", "sliders")
            left, right = st.columns(2)
            show(charts.k_curve_chart(kc["values"], kc["chosen"]), left)
            with right:
                ui.explain(f"Jumlah fitur dipilih lewat {kc['folds']}-fold cross validation pada {number(kc['n'])} data "
                           "<b>training</b>, dengan SMOTE dan seleksi dijalankan di dalam tiap fold. Aturannya: jumlah "
                           f"terkecil yang accuracy-nya tidak lebih dari {kc['tolerance'] * 100:.1f} poin di bawah yang "
                           f"terbaik. Hasilnya <b>{kc['chosen']} fitur</b>.")
                ui.explain("Selisih antar jumlah fitur kecil dibanding simpangan baku, jadi seleksi ini terutama "
                           "menyederhanakan model, bukan menaikkan accuracy secara berarti.")
        else:
            need_analysis()

    with tabs[6]:
        svc = model.svm_.calibrated_classifiers_[0].estimator
        n_sv = int(svc.n_support_.sum())
        ui.metric_cards([("database", "Data latih SVM", number(model.n_train_resampled_), "Hasil SMOTE"),
                         ("columns", "Fitur", len(model.selected_), ", ".join(model.selected_)),
                         ("cpu", "Kernel", "RBF", "C = 1.0, gamma = scale"),
                         ("target", "Support vectors", number(n_sv), f"{n_sv / model.n_train_resampled_:.1%} dari data latih")])
        with panel("math"):
            st.markdown("**Soft margin** dan **kernel RBF**:")
            st.latex(r"\min_{w,b,\xi}\ \frac{1}{2}\lVert w\rVert^2 + C\sum_i \xi_i \quad\text{dengan}\quad "
                     r"y_i\,(w^\top\phi(x_i)+b)\ge 1-\xi_i,\ \ \xi_i\ge 0")
            st.latex(r"K(x,x') = \exp(-\gamma\lVert x-x'\rVert^2)\qquad f(x)=\sum_{i\in SV}\alpha_i y_i K(x_i,x)+b")
            st.markdown("**Estimasi probabilitas** (kalibrasi sigmoid):")
            st.latex(r"P(y=1\mid x)=\frac{1}{1+\exp(A\,f(x)+B)}")
        st.code("model = CardioModel(n_features=5)          # core.py\nmodel.fit(X_train, y_train)\n"
                "#  1. imputer + scaler dipelajari dari X_train\n#  2. SMOTE pada data training\n"
                "#  3. information gain -> pilih 5 fitur\n#  4. SVC(kernel='rbf', C=1.0, gamma='scale') + kalibrasi sigmoid",
                language="python")

    with tabs[7]:
        sample = X_test.head(6)
        processed = pd.DataFrame(model.transform(sample), columns=model.selected_, index=sample.index)
        ui.metric_cards([("file", "Data testing awal", f"{number(len(X_test))} x {X_test.shape[1]}", "Seluruh fitur"),
                         ("columns", "Setelah diproses", f"{number(len(X_test))} x {len(model.selected_)}", "Fitur terpilih")])
        left, right = st.columns(2)
        with left:
            st.markdown("**Sebelum** (satuan asli)")
            table(sample.round(2))
        with right:
            st.markdown("**Sesudah** (imputasi, scaling, kolom terpilih)")
            table(processed.round(3))
        ui.explain("Data testing hanya melewati <b>transform</b> dengan median, rata-rata, simpangan baku, dan kolom "
                   "terpilih milik data training. Tidak ada SMOTE, tidak ada penghitungan ulang information gain.")

    with tabs[8]:
        result = pd.DataFrame({"Label asli": r["y_test"], "Prediksi": r["pred"], "Probabilitas kelas 1": r["p1"]},
                              index=r["test_index"])
        result["Benar"] = np.where(result["Label asli"] == result["Prediksi"], "Ya", "Tidak")
        table(result.head(20).round(3))
        st.caption(f"20 dari {number(len(result))} data testing. Prediksi = kelas dengan probabilitas terbesar.")
        ui.explain(f"Seluruh {number(len(result))} data testing diprediksi; {number(int((result['Benar'] == 'Ya').sum()))} "
                   "di antaranya benar.")

    with tabs[9]:
        left, right = st.columns(2)
        show(charts.confusion(r["cm"]), left)
        tn, fp, fn, tp = r["cm"].ravel()
        with right:
            with panel("cmtext"):
                st.markdown(f"- **True Negative ({number(int(tn))}):** kelas 0 diprediksi kelas 0\n"
                            f"- **False Positive ({number(int(fp))}):** kelas 0 diprediksi kelas 1\n"
                            f"- **False Negative ({number(int(fn))}):** kelas 1 diprediksi kelas 0\n"
                            f"- **True Positive ({number(int(tp))}):** kelas 1 diprediksi kelas 1")

    with tabs[10]:
        ui.metric_cards([("target", "Accuracy", f"{r['accuracy']:.2%}", "Prediksi benar dari seluruh data testing"),
                         ("search", "Precision", f"{r['precision']:.2%}", "Ketepatan prediksi kelas 1"),
                         ("radar", "Recall", f"{r['recall']:.2%}", "Data kelas 1 yang berhasil dikenali"),
                         ("scale", "F1-Score", f"{r['f1']:.2%}", "Keseimbangan precision dan recall")])
        with panel("formula2"):
            st.latex(r"\text{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}\qquad \text{Precision}=\frac{TP}{TP+FP}")
            st.latex(r"\text{Recall}=\frac{TP}{TP+FN}\qquad F1=2\cdot\frac{\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}")
        ui.explain("Pembahasan lengkap, kurva ROC, cross validation, dan perbandingan ada di halaman Evaluasi Model.")


# =============================================================================
# 5. EVALUASI MODEL
# =============================================================================
def page_evaluation():
    ui.header("Evaluasi Model", "Performa SVM kernel RBF pada data testing yang tidak ikut dilatih.", "gauge")
    r = evaluate_model()
    a = load_analysis()
    st.caption(f"Data training: {number(r['n_train'])} (80%). Data testing: {number(r['n_test'])} (20%). "
               "Stratified, random_state 42, C = 1.0, gamma = scale.")
    ui.metric_cards([
        ("target", "Accuracy", f"{r['accuracy']:.2%}", "Prediksi benar dari seluruh data testing"),
        ("search", "Precision", f"{r['precision']:.2%}", "Ketepatan prediksi kelas 1"),
        ("radar", "Recall", f"{r['recall']:.2%}", "Data kelas 1 yang berhasil dikenali"),
        ("scale", "F1-Score", f"{r['f1']:.2%}", "Keseimbangan precision dan recall"),
    ])
    tn, fp, fn, tp = r["cm"].ravel()
    tabs = st.tabs(["Confusion matrix", "Kurva dan probabilitas", "Validasi silang",
                    "Perbandingan model", "Pengaruh fitur", "SMOTE dan seleksi fitur"])
    with tabs[0]:
        left, right = st.columns(2)
        show(charts.confusion(r["cm"]), left)
        show(charts.metric_bars(list(METRIC_NAMES.values())[:4],
                                [r[k] for k in list(METRIC_NAMES)[:4]], r["baseline"]), right)
        ui.section("Classification report", "file")
        report = pd.DataFrame({k: v for k, v in r["report"].items() if k != "accuracy"}).T
        report["support"] = report["support"].astype(int)
        table(report.round(4))
        ui.section("Metrik tambahan", "scale")
        table(pd.DataFrame([
            ("Specificity", f"{r['specificity']:.2%}", "TN / (TN + FP)", "Data kelas 0 yang dikenali"),
            ("Negative predictive value", f"{r['npv']:.2%}", "TN / (TN + FN)", "Ketepatan prediksi kelas 0"),
            ("Balanced accuracy", f"{r['balanced']:.2%}", "(Recall + Specificity) / 2", "Rata-rata dua kelas"),
        ], columns=["Metrik", "Nilai", "Rumus", "Arti"]), hide_index=True)
        with panel("formula"):
            st.latex(r"\text{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}\qquad \text{Precision}=\frac{TP}{TP+FP}")
            st.latex(r"\text{Recall}=\frac{TP}{TP+FN}\qquad F1=2\cdot\frac{\text{Precision}\cdot\text{Recall}}"
                     r"{\text{Precision}+\text{Recall}}")
        ui.section("Interpretasi", "info")
        with panel("interpret"):
            st.markdown(
                f"- Model mengklasifikasikan **{r['accuracy']:.2%}** data testing dengan benar, dibandingkan "
                f"**{r['baseline']:.2%}** bila selalu menebak kelas mayoritas.\n"
                f"- Dari seluruh data yang diprediksi kelas 1, **{r['precision']:.2%}** memang berlabel 1 "
                f"({number(int(fp))} *false positive*).\n"
                f"- Dari seluruh data berlabel 1, **{r['recall']:.2%}** berhasil dikenali; "
                f"**{number(int(fn))}** data terlewat (*false negative*).\n"
                "- Tingkat kesalahan ini menunjukkan model **tidak layak dipakai untuk diagnosis**.")
    with tabs[1]:
        ui.metric_cards([
            ("chart", "ROC-AUC", f"{r['auc']:.4f}", "1 = sempurna, 0,5 = acak"),
            ("radar", "Average precision", f"{r['ap']:.4f}", "Ringkasan kurva precision-recall"),
            ("target", "Brier score", f"{r['brier']:.4f}", "Makin kecil makin baik; tebakan 0,5 = 0,25"),
        ])
        left, right = st.columns(2)
        show(charts.curve(*r["roc"], "Kurva ROC", "False positive rate", "True positive rate",
                          f"SVM RBF (AUC {r['auc']:.3f})", ([0, 1], [0, 1]), "Acak"), left)
        base = float(np.mean(r["y_test"]))
        show(charts.curve(*r["pr"], "Kurva Precision-Recall", "Recall", "Precision",
                          f"SVM RBF (AP {r['ap']:.3f})", ([0, 1], [base, base]), "Proporsi kelas 1"), right)
        left, right = st.columns(2)
        show(charts.curve(*r["calibration"], "Kurva Kalibrasi", "Rata-rata probabilitas prediksi",
                          "Proporsi aktual kelas 1", "SVM RBF", ([0, 1], [0, 1]), "Kalibrasi sempurna",
                          marker="o"), left)
        with right:
            ui.explain("Kurva ROC dan precision-recall menunjukkan performa pada berbagai batas keputusan. "
                       "Aplikasi memakai batas 0,5.")
            ui.explain("Pada kurva kalibrasi, titik yang dekat garis putus-putus berarti probabilitas model "
                       "mendekati proporsi nyata pada data testing ini. Ini tidak menjamin hal yang sama pada "
                       "populasi lain.")
        show(charts.probability_hist(r["p1"], r["y_test"]))
    with tabs[2]:
        if not a or "cv" not in a:
            need_analysis()
        else:
            folds = pd.DataFrame(a["cv"]["folds"]).rename(columns=METRIC_NAMES)
            folds.index = [f"Fold {i + 1}" for i in range(len(folds))]
            mean, std = folds.mean(), folds.std(ddof=0)
            ui.metric_cards([
                ("target", "Accuracy CV", f"{mean['Accuracy']:.2%}", f"Simpangan baku {std['Accuracy']:.2%}"),
                ("radar", "Recall CV", f"{mean['Recall']:.2%}", f"Simpangan baku {std['Recall']:.2%}"),
                ("scale", "F1-Score CV", f"{mean['F1-Score']:.2%}", f"Simpangan baku {std['F1-Score']:.2%}"),
                ("chart", "ROC-AUC CV", f"{mean['ROC-AUC']:.4f}", f"Simpangan baku {std['ROC-AUC']:.4f}"),
            ])
            show(charts.grouped(folds, "Stratified 5-Fold Cross Validation (data training)", "Fold", "Nilai (%)"))
            summary = folds.copy()
            summary.loc["Rata-rata"] = mean
            summary.loc["Simpangan baku"] = std
            table(summary.round(4))
            gap = a["fit"]["train"] - a["fit"]["test"]
            ui.section("Training dibanding testing", "split")
            ui.metric_cards([("database", "Accuracy training", f"{a['fit']['train']:.2%}", "Data yang dilatih"),
                             ("gauge", "Accuracy testing", f"{a['fit']['test']:.2%}", "Data baru"),
                             ("scale", "Selisih", f"{gap * 100:.2f} poin", "Indikator overfitting")])
            verdict = ("Selisihnya kecil, sehingga tidak terlihat tanda overfitting yang berarti."
                       if abs(gap) < .02 else "Selisihnya cukup terlihat; ada indikasi model menghafal data training.")
            ui.explain(verdict + " Cross validation menguji kestabilan hasil pada lima pembagian data berbeda. "
                       "Pada tiap fold, imputasi, scaling, SMOTE, dan seleksi fitur dilakukan ulang hanya dari data "
                       "latih fold tersebut, dengan SVM tanpa kalibrasi.")
    with tabs[3]:
        if not a or "comparison" not in a:
            need_analysis()
        else:
            comp = a["comparison"]
            frame = pd.DataFrame({name: {METRIC_NAMES[m]: v[0] for m, v in s.items()}
                                  for name, s in comp["models"].items()}).T
            show(charts.grouped(frame[["Accuracy", "Precision", "Recall", "F1-Score"]],
                                "Perbandingan Algoritma", "Model", "Nilai (%)"))
            table(frame.round(4))
            ui.explain(f"Uji ini memakai sampel terstratifikasi {number(comp['n'])} data training dengan "
                       f"{comp['folds']}-fold cross validation, tanpa kalibrasi probabilitas. Angkanya tidak "
                       "sebanding langsung dengan hasil data testing model utama.")
            grid = pd.DataFrame(a["grid"])
            pivot = grid.pivot(index="C", columns="gamma", values="accuracy")[["0.01", "scale", "0.5"]]
            ui.section("Uji parameter C dan gamma", "sliders")
            left, right = st.columns([3, 2])
            show(charts.grid_heatmap(pivot), left)
            best = grid.loc[grid["accuracy"].idxmax()]
            base = grid[(grid.C == 1.0) & (grid.gamma == "scale")]["accuracy"].iloc[0]
            with right:
                ui.explain(f"Kombinasi terbaik pada sampel: C = <b>{best.C:g}</b>, gamma = <b>{best.gamma}</b> "
                           f"({best.accuracy:.2%}). Konfigurasi aplikasi (C = 1, gamma = scale): {base:.2%}, "
                           f"selisih {(best.accuracy - base) * 100:.2f} poin.")
                ui.explain("Model utama tetap memakai konfigurasi awal. Uji ini bahan pembahasan, "
                           "dan tidak menyentuh data testing.")
    with tabs[4]:
        if not a or "importance" not in a:
            need_analysis()
        else:
            imp = a["importance"]
            order = sorted(imp["values"], key=lambda k: imp["values"][k][0], reverse=True)
            show(charts.horizontal([FEATURE_NAMES[k] for k in order], [imp["values"][k][0] * 100 for k in order],
                                   [imp["values"][k][1] * 100 for k in order], "Permutation Importance",
                                   "Penurunan accuracy saat fitur diacak (poin persen)", "Fitur"))
            ui.explain(f"Dihitung pada sampel {number(imp['n'])} data testing, {imp['repeats']} kali pengacakan. "
                       "Nilai besar berarti model lebih bergantung pada fitur itu. Ini bukan bukti sebab-akibat, "
                       "dan fitur yang saling berkorelasi dapat berbagi pengaruh.")
    with tabs[5]:
        if not a or "ablation" not in a:
            need_analysis()
        else:
            ab = a["ablation"]
            frame = pd.DataFrame({n: {METRIC_NAMES[m]: v[m] for m in METRIC_NAMES} for n, v in ab.items()}).T
            show(charts.grouped(frame[["Accuracy", "Precision", "Recall", "F1-Score"]],
                                "Pengaruh SMOTE dan Seleksi Fitur (data testing)", "Konfigurasi", "Nilai (%)"))
            info = pd.DataFrame({n: {"Data latih": number(v["n_train"]), "Data sintetis": number(v["n_synthetic"]),
                                     "Jumlah fitur": len(v["selected"])} for n, v in ab.items()}).T
            table(frame.round(4).join(info))
            base, main = ab["Tanpa SMOTE, semua fitur"], ab["SMOTE + seleksi IG (model utama)"]
            d_acc, d_rec = main["accuracy"] - base["accuracy"], main["recall"] - base["recall"]
            d_auc = main["roc_auc"] - base["roc_auc"]
            small = abs(d_acc) < .005 and abs(d_rec) < .01
            ui.explain(f"Dibanding tanpa SMOTE dan tanpa seleksi, konfigurasi utama berbeda <b>{pct_points(d_acc)}</b> "
                       f"pada accuracy dan <b>{pct_points(d_rec)}</b> pada recall. "
                       + ("Selisih ini sangat kecil: dataset hampir seimbang sehingga SMOTE hampir tidak mengubah data. "
                          if small else "Selisih ini cukup terlihat pada data testing ini. ")
                       + f"ROC-AUC berubah {d_auc:+.4f}; perubahan ini muncul pada konfigurasi yang memakai seleksi fitur, "
                       "sehingga fitur yang dibuang masih menyumbang sedikit informasi pada urutan skor. "
                       "Semua model di sini adalah SVM tanpa kalibrasi, dilatih pada data training penuh.")
            if "imbalance" in a:
                im = a["imbalance"]
                ui.section("Simulasi data timpang", "scale")
                rows = {n: {METRIC_NAMES[m]: v[m] for m in METRIC_NAMES} for n, v in im["models"].items()}
                table(pd.DataFrame(rows).T.round(4))
                no, yes = im["models"]["Tanpa SMOTE"], im["models"]["Dengan SMOTE"]
                ui.explain(f"Agar fungsi SMOTE terlihat, data training sengaja dibuat timpang (kelas 0: "
                           f"{number(im['counts']['0'])}, kelas 1: {number(im['counts']['1'])}); data testing tetap yang asli. "
                           f"SMOTE mengubah recall sebesar <b>{pct_points(yes['recall'] - no['recall'])}</b> dan accuracy "
                           f"sebesar <b>{pct_points(yes['accuracy'] - no['accuracy'])}</b>. Ini simulasi, bukan model aplikasi.")


# =============================================================================
# 6. PREDIKSI
# =============================================================================
def fill_example(key: str):
    st.session_state.update(EXAMPLES[key])
    st.session_state.pop("result", None)


def reset_form():
    for key in EXAMPLES["A"]:
        st.session_state[key] = None
    st.session_state.pop("result", None)


def report_html(row: dict, pred: int, proba) -> str:
    shown = {"gender": GENDER, "cholesterol": LEVEL, "gluc": LEVEL, "smoke": SMOKE, "alco": ALCO,
             "active": ACTIVE}
    rows = "".join(
        f"<tr><td>{FEATURE_NAMES[k]}</td><td>{htmllib.escape(str(shown[k][v] if k in shown else f'{v:g}'))}</td></tr>"
        for k, v in row.items())
    return ("<!doctype html><html lang='id'><meta charset='utf-8'><title>Laporan CardioPredict</title>"
            "<style>body{font-family:system-ui,sans-serif;max-width:640px;margin:32px auto;padding:0 16px;color:#1E293B}"
            "h1{color:#163B73}table{width:100%;border-collapse:collapse}td{border:1px solid #CBD5E1;padding:8px}"
            ".d{background:#FFF3F4;border:1px solid #FFC4C9;padding:12px;border-radius:8px}</style>"
            f"<h1>CardioPredict</h1><h2>Hasil Prediksi: Kelas {pred}</h2><p>{RESULT_TEXT[pred]}</p>"
            f"<p>Estimasi probabilitas kelas 0: {proba[0]:.1%}. Kelas 1: {proba[1]:.1%}.</p>"
            f"<h3>Data masukan</h3><table>{rows}</table><p class='d'>{DISCLAIMER}</p></html>")


def page_prediction():
    ui.header("Prediksi", "Isi seluruh data, lalu tekan tombol prediksi.", "heart-pulse")
    model = load_model_with_spinner()
    c1, c2, c3, _ = st.columns([1, 1, 1, 1])
    c1.button("Isi contoh A", on_click=fill_example, args=("A",), key="ex_a")
    c2.button("Isi contoh B", on_click=fill_example, args=("B",), key="ex_b")
    c3.button("Kosongkan", on_click=reset_form, key="ex_reset")
    st.caption("Contoh A dan B adalah data fiktif untuk demonstrasi.")
    with st.form("form_prediksi"):
        ui.section("Informasi pasien", "user")
        c1, c2 = st.columns(2)
        age = c1.number_input("Usia (tahun)", value=None, step=1.0, format="%.0f", placeholder="contoh: 50", key="f_age")
        gender = c2.selectbox("Jenis kelamin", list(GENDER), index=None, format_func=GENDER.get,
                              placeholder="Pilih", key="f_gender")
        ui.section("Antropometri", "ruler")
        c1, c2 = st.columns(2)
        height = c1.number_input("Tinggi badan (cm)", value=None, step=1.0, format="%.0f",
                                 placeholder="contoh: 165", key="f_height")
        weight = c2.number_input("Berat badan (kg)", value=None, step=0.5, format="%.1f",
                                 placeholder="contoh: 70", key="f_weight")
        ui.section("Tekanan darah", "pulse")
        c1, c2 = st.columns(2)
        ap_hi = c1.number_input("Sistolik / ap_hi (mmHg)", value=None, step=1.0, format="%.0f",
                                placeholder="contoh: 120", key="f_ap_hi")
        ap_lo = c2.number_input("Diastolik / ap_lo (mmHg)", value=None, step=1.0, format="%.0f",
                                placeholder="contoh: 80", key="f_ap_lo")
        ui.section("Kondisi kesehatan", "drop")
        c1, c2 = st.columns(2)
        chol = c1.selectbox("Kolesterol", list(LEVEL), index=None, format_func=LEVEL.get, placeholder="Pilih",
                            key="f_chol")
        gluc = c2.selectbox("Glukosa", list(LEVEL), index=None, format_func=LEVEL.get, placeholder="Pilih",
                            key="f_gluc")
        ui.section("Kebiasaan hidup", "run")
        c1, c2, c3 = st.columns(3)
        yes_no = {0: "Tidak", 1: "Ya"}
        smoke = c1.radio("Merokok", [1, 0], index=None, format_func=yes_no.get, horizontal=True, key="f_smoke")
        alco = c2.radio("Konsumsi alkohol", [1, 0], index=None, format_func=yes_no.get, horizontal=True, key="f_alco")
        active = c3.radio("Aktivitas fisik", [1, 0], index=None, format_func=ACTIVE.get, horizontal=True,
                          key="f_active")
        submitted = st.form_submit_button("PREDIKSI SEKARANG", type="primary")

    if submitted:
        errors = core.validate_input({
            "Usia": age, "Jenis kelamin": gender, "Tinggi badan (cm)": height, "Berat badan (kg)": weight,
            "Tekanan darah sistolik": ap_hi, "Tekanan darah diastolik": ap_lo, "Kolesterol": chol,
            "Glukosa": gluc, "Merokok": smoke, "Konsumsi alkohol": alco, "Aktivitas fisik": active})
        if errors:
            st.session_state.pop("result", None)
            st.error("Mohon perbaiki input berikut:\n\n" + "\n".join(f"- {e}" for e in errors))
        else:
            # Nama dan urutan kolom sama persis dengan saat training
            values = dict(zip(FEATURES, [age, gender, height, weight, ap_hi, ap_lo, chol, gluc, smoke, alco, active]))
            row = pd.DataFrame([values], columns=FEATURES)
            with st.spinner("Memproses prediksi..."):
                pred = int(model.predict(row)[0])
                proba = model.predict_proba(row)[0].tolist()
            st.session_state["result"] = (values, pred, proba)
            st.success("Prediksi selesai diproses.")

    if "result" in st.session_state:
        values, pred, proba = st.session_state["result"]
        df = get_clean()[0]
        if not df["age"].min() <= values["age"] <= df["age"].max():
            st.warning(f"Usia di luar rentang dataset ({df['age'].min():.1f} - {df['age'].max():.1f} tahun), "
                       "sehingga hasil model kurang dapat diandalkan.")
        ui.result_card(pred, proba, RESULT_TEXT[pred], CLASS)
        st.caption("Probabilitas adalah estimasi model (kalibrasi sigmoid dari skor SVM) dan belum tentu "
                   "terkalibrasi untuk populasi atau individu tertentu.")
        ui.explain(f"Model hanya memakai {len(model.selected_)} fitur yang lolos seleksi information gain: "
                   f"<b>{', '.join(FEATURE_NAMES[f] for f in model.selected_)}</b>. Isian lain tetap divalidasi, "
                   "tetapi tidak memengaruhi hasil.")
        ui.section("Input dibanding median dataset", "scale")
        numeric = ["age", "height", "weight", "ap_hi", "ap_lo"]
        med = df.groupby(TARGET)[numeric].median()
        table(pd.DataFrame({"Faktor": [FEATURE_NAMES[c] for c in numeric],
                            "Input": [values[c] for c in numeric],
                            "Median kelas 0": med.loc[0].to_numpy(),
                            "Median kelas 1": med.loc[1].to_numpy()}).round(1), hide_index=True)
        st.caption("Perbandingan ini hanya deskriptif dan tidak menjelaskan alasan keputusan model.")
        st.download_button("Unduh laporan hasil", report_html(values, pred, proba), "laporan_cardiopredict.html",
                           "text/html", key="dl_report")
        with st.expander("Lihat data yang dikirim ke model"):
            table(pd.DataFrame([values], columns=FEATURES), hide_index=True)
    ui.disclaimer(DISCLAIMER)


# =============================================================================
# 7. PEMBAHASAN DAN KESIMPULAN
# =============================================================================
def page_discussion():
    ui.header("Pembahasan dan Kesimpulan", "Rangkuman temuan data, performa model, keterbatasan, dan saran.", "book")
    df = get_clean()[0]
    r = evaluate_model()
    a = load_analysis()
    model = get_model()
    tn, fp, fn, tp = r["cm"].ravel()
    ages, pressure = age_groups(df), pressure_groups(df)
    chol = df.groupby("cholesterol")[TARGET].mean()
    corr = df.corr()[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)

    ui.section("Temuan dari data", "search")
    ui.tiles([
        ("pulse", "Tekanan darah", f"Proporsi kelas 1 naik dari {pressure.iloc[0]:.1%} (sistolik < 120) menjadi "
         f"{pressure.iloc[-1]:.1%} (160 ke atas). Korelasi sistolik dengan target: {corr['ap_hi']:.2f}."),
        ("user", "Usia", f"Proporsi kelas 1 pada usia di bawah 45 tahun {ages.iloc[0]:.1%}, sedangkan pada 60 "
         f"tahun ke atas {ages.iloc[-1]:.1%}."),
        ("drop", "Kolesterol", f"Proporsi kelas 1: normal {chol[1]:.1%}, di atas normal {chol[2]:.1%}, "
         f"tinggi {chol[3]:.1%}."),
        ("run", "Kebiasaan hidup", f"Korelasi linear merokok ({corr['smoke']:.2f}), alkohol ({corr['alco']:.2f}), "
         f"dan aktivitas ({corr['active']:.2f}) sangat lemah. Data ini dilaporkan sendiri sehingga bisa bias, "
         "dan bukan berarti kebiasaan tersebut tidak berpengaruh."),
    ])
    ui.section("Pembahasan performa model", "gauge")
    with panel("performance"):
        text = (f"SVM RBF mencapai accuracy **{r['accuracy']:.2%}**, precision **{r['precision']:.2%}**, recall "
                f"**{r['recall']:.2%}**, F1-score **{r['f1']:.2%}**, dan ROC-AUC **{r['auc']:.3f}** pada "
                f"{number(r['n_test'])} data testing. Angka ini {((r['accuracy'] - r['baseline']) * 100):.1f} poin "
                "di atas tebakan kelas mayoritas.\n\n"
                f"Recall lebih rendah daripada specificity ({r['specificity']:.2%}): model lebih sering melewatkan "
                f"data kelas 1 ({number(int(fn))}) daripada memberi alarm keliru ({number(int(fp))}). Pada "
                "skrining kesehatan, data yang terlewat umumnya lebih berisiko, sehingga batas keputusan "
                "perlu dikaji bila tujuannya skrining.")
        if a and "cv" in a:
            acc = np.array(a["cv"]["folds"]["accuracy"])
            text += (f"\n\nCross validation 5-fold menghasilkan accuracy rata-rata **{acc.mean():.2%}** "
                     f"(simpangan baku {acc.std():.2%}). Accuracy training {a['fit']['train']:.2%} dan testing "
                     f"{a['fit']['test']:.2%}.")
        st.markdown(text)
        if a and "comparison" in a:
            models = a["comparison"]["models"]
            ranking = sorted(models, key=lambda k: models[k]["accuracy"][0], reverse=True)
            st.markdown("Pada uji pembanding (sampel data training), urutan accuracy: " + ", ".join(
                f"{k} {models[k]['accuracy'][0]:.2%}" for k in ranking) + ".")
        if a and "importance" in a:
            imp = a["importance"]["values"]
            top = sorted(imp, key=lambda k: imp[k][0], reverse=True)[:3]
            st.markdown("Fitur yang paling diandalkan model menurut permutation importance: **" +
                        "**, **".join(FEATURE_NAMES[k] for k in top) + "**.")
    ui.section("Pembahasan SMOTE dan seleksi fitur", "radar")
    with panel("smote_discuss"):
        gains = model.gain_table()
        text = (f"SMOTE diterapkan **hanya pada data training** dan menambah **{number(model.n_synthetic_)}** data "
                f"sintetis (kelas 0: {number(model.counts_before_[0])}, kelas 1: {number(model.counts_before_[1])}). "
                "Jumlahnya kecil karena dataset ini sudah hampir seimbang.\n\n"
                f"Seleksi information gain, dihitung dari data training hasil SMOTE, memilih **{len(model.selected_)}** "
                f"fitur: **{', '.join(FEATURE_NAMES[f] for f in model.selected_)}**. Fitur dengan information gain "
                f"tertinggi adalah **{FEATURE_NAMES[gains.iloc[0]['Fitur']]}** ({gains.iloc[0]['Information gain (bit)']:.4f} bit).")
        if a and "ablation" in a:
            ab = a["ablation"]
            base, main = ab["Tanpa SMOTE, semua fitur"], ab["SMOTE + seleksi IG (model utama)"]
            text += (f"\n\nPada data testing, dibanding tanpa SMOTE dan seleksi, accuracy berubah "
                     f"{pct_points(main['accuracy'] - base['accuracy'])}, recall {pct_points(main['recall'] - base['recall'])}, "
                     f"dan ROC-AUC {main['roc_auc'] - base['roc_auc']:+.4f}.")
        if a and "imbalance" in a:
            im = a["imbalance"]["models"]
            text += (f"\n\nPada simulasi data training yang sengaja dibuat timpang, SMOTE mengubah recall sebesar "
                     f"{pct_points(im['Dengan SMOTE']['recall'] - im['Tanpa SMOTE']['recall'])}. Artinya SMOTE bermanfaat "
                     "bila kelas memang timpang, tetapi nyaris tidak berpengaruh pada dataset ini.")
        st.markdown(text)
    ui.section("Kesimpulan", "check")
    with panel("conclusion"):
        st.markdown(
            "1. Alur Machine Learning (preprocessing, split, SMOTE pada data training, seleksi information gain, "
            "pelatihan SVM, evaluasi) berhasil diintegrasikan dalam satu aplikasi web tanpa kebocoran data.\n"
            f"2. SVM kernel RBF mampu mengklasifikasikan data testing dengan accuracy {r['accuracy']:.2%} "
            f"dan ROC-AUC {r['auc']:.3f}.\n"
            "3. Pembersihan data penting karena dataset memuat nilai tekanan darah, tinggi, dan berat yang "
            "tidak wajar.\n"
            "4. Hasil model belum cukup untuk keputusan medis dan hanya ditujukan untuk edukasi serta penelitian.")
    ui.section("Keterbatasan dan saran", "alert")
    left, right = st.columns(2)
    with left:
        with panel("limits"):
            st.markdown("**Keterbatasan**\n\n- Sumber populasi dan cara pengumpulan data tidak dapat diverifikasi "
                        "dari file.\n- Tidak ada riwayat keluarga, pola makan, atau hasil pemeriksaan lanjutan.\n"
                        "- Model utama belum melalui pencarian hyperparameter menyeluruh.\n"
                        "- Belum ada validasi eksternal maupun klinis.")
    with right:
        with panel("suggest"):
            st.markdown("**Saran pengembangan**\n\n- Pencarian hyperparameter dengan nested cross validation.\n"
                        "- Menambah fitur turunan seperti IMT dan tekanan nadi, lalu mengujinya.\n"
                        "- Mengkaji batas keputusan sesuai kebutuhan recall.\n"
                        "- Validasi pada dataset dari populasi lain.")


# =============================================================================
# 8. TENTANG SISTEM
# =============================================================================
def page_about():
    ui.header("Tentang Sistem", "Latar belakang, penyakit kardiovaskular, algoritma SVM, dan dataset.", "info")
    tabs = st.tabs(["Latar belakang", "Penyakit kardiovaskular", "Algoritma SVM", "Dataset", "Sistem"])
    with tabs[0]:
        with panel("background"):
            st.markdown(
                "**Latar belakang.** Menurut WHO, penyakit kardiovaskular menyebabkan sekitar 19,8 juta kematian "
                "pada 2022, kira-kira 32% dari seluruh kematian di dunia. Pengenalan faktor risiko sejak dini "
                "penting, dan Machine Learning dapat dipelajari sebagai cara menemukan pola pada data kesehatan. "
                "([Lembar fakta WHO](https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds)))\n\n"
                "**Rumusan masalah**\n1. Bagaimana mengolah data kesehatan pasien agar layak dipakai melatih model?\n"
                "2. Bagaimana performa SVM kernel RBF dalam mengklasifikasikan label cardio?\n"
                "3. Bagaimana menyajikan proses dan hasilnya dalam aplikasi web yang mudah dipahami?\n\n"
                "**Tujuan.** Membangun aplikasi yang mengolah data, melatih dan mengevaluasi SVM, "
                "memvisualisasikan temuan, serta mendemonstrasikan prediksi.\n\n"
                "**Manfaat.** Media pembelajaran Machine Learning, bahan penelitian awal, dan demonstrasi sistem "
                "prediksi kesehatan.\n\n"
                "**Batasan masalah.** Satu dataset, klasifikasi dua kelas, 11 fitur, dan tidak untuk diagnosis.")
    with tabs[1]:
        with panel("cvd"):
            st.markdown("**Penyakit kardiovaskular** adalah sekelompok gangguan pada jantung dan pembuluh darah, "
                        "antara lain penyakit jantung koroner, penyakit pembuluh darah otak, dan penyakit arteri perifer.")
        ui.tiles([
            ("pulse", "Tekanan darah", "Diwakili kolom ap_hi dan ap_lo."),
            ("drop", "Gula dan lemak darah", "Diwakili kolom gluc dan cholesterol."),
            ("ruler", "Berat dan tinggi badan", "Diwakili kolom weight dan height."),
            ("run", "Perilaku", "Diwakili kolom smoke, alco, dan active."),
            ("user", "Demografi", "Diwakili kolom age dan gender."),
        ])
        ui.explain("Faktor lain seperti pola makan, polusi udara, stres, dan keturunan tidak tercatat pada dataset.")
    with tabs[2]:
        ui.tiles([
            ("cpu", "Support Vector Machine", "Algoritma supervised learning untuk klasifikasi yang mencari "
             "pemisah antar kelas dengan margin selebar mungkin."),
            ("split", "Hyperplane", "Batas pemisah: garis pada 2 dimensi, bidang pada dimensi lebih tinggi."),
            ("target", "Support vectors", "Data latih di sekitar atau di dalam margin yang menentukan posisi batas."),
            ("radar", "Kernel RBF", "Mengukur kemiripan antar data sehingga batas pemisah dapat melengkung."),
            ("sliders", "C dan gamma", "C mengatur hukuman atas kesalahan. Gamma mengatur seberapa lokal "
             "pengaruh tiap titik."),
            ("copy", "SMOTE", "Membuat data sintetis kelas minoritas dari tetangga terdekat. Hanya pada data training."),
            ("radar", "Information Gain", "Mengukur berkurangnya ketidakpastian kelas bila nilai fitur diketahui; "
             "dipakai untuk memilih fitur."),
            ("scale", "Alasan penggunaan", "Cocok untuk dua kelas dan pola non-linear. Kelemahannya: lambat pada "
             "data besar dan sulit dijelaskan."),
        ])
        with panel("how"):
            st.markdown("**Cara kerja singkat:** fitur distandardisasi, kernel menghitung kemiripan antar data, "
                        "SVM menentukan support vectors dan bobotnya, lalu data baru diklasifikasikan menurut sisi "
                        "batas keputusan. Rumus lengkap ada di halaman Alur Proses.")
    with tabs[3]:
        table(pd.DataFrame(ATTRIBUTES, columns=["Atribut", "Keterangan"]), hide_index=True)
        ui.explain("Batasan dataset: sebagian nilai tidak wajar; merokok, alkohol, dan aktivitas berdasarkan "
                   "pengakuan; rentang usia terbatas; kelas yang seimbang belum tentu mencerminkan prevalensi nyata.")
    with tabs[4]:
        ui.tiles([
            ("book", "Tujuan penggunaan", "Edukasi, penelitian, pembelajaran Machine Learning, dan demonstrasi."),
            ("cpu", "Teknologi", "Python, Streamlit, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib."),
            ("alert", "Status", "Belum divalidasi secara klinis dan bukan alat diagnosis."),
        ])
    ui.disclaimer(DISCLAIMER)


# kunci: (judul menu, ikon, fungsi halaman)
PAGES = {
    "dashboard": ("Dashboard", "home", page_dashboard),
    "dataset": ("Dataset", "database", page_dataset),
    "eda": ("Exploratory Data Analysis", "chart", page_eda),
    "metode": ("Alur Proses", "flow", page_method),
    "evaluasi": ("Evaluasi Model", "gauge", page_evaluation),
    "prediksi": ("Prediksi", "heart-pulse", page_prediction),
    "pembahasan": ("Pembahasan", "book", page_discussion),
    "tentang": ("Tentang Sistem", "info", page_about),
}


def main():
    logo = ASSETS / "logo.png"
    st.set_page_config(page_title="CardioPredict", page_icon=str(logo) if logo.exists() else None,
                       layout="wide", initial_sidebar_state="auto")
    ui.inject_css({f"nav_{slug}": icon for slug, (_, icon, _) in PAGES.items()})
    current = st.session_state.setdefault("page", "dashboard")
    with st.sidebar:
        ui.brand()
        for slug, (title, _, _) in PAGES.items():
            st.button(title, key=f"nav_{slug}", on_click=go_to, args=(slug,),
                      type="primary" if slug == current else "secondary")
        ui.html('<div class="sidenote">Untuk edukasi dan penelitian.<br>Bukan alat diagnosis medis.</div>')
    try:
        PAGES[current][2]()
    except FileNotFoundError:
        st.error("File cardio_train.csv tidak ditemukan. Letakkan di folder yang sama dengan app.py.")
    except (ValueError, pd.errors.ParserError) as exc:
        st.error(f"Terjadi kesalahan saat memproses data: {exc}")


if __name__ == "__main__":
    main()
