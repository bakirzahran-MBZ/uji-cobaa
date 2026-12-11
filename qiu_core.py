"""
qiu_core.py
Fungsi inti untuk analisis Quality in Use (ISO/IEC 25010) Sistem Informasi Akademik
dan klasifikasi Random Forest (Rendah / Sedang / Tinggi).
Dipakai oleh dashboard Streamlit (app.py). Alurnya sama dengan notebook.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_validate,
                                     train_test_split)

# ---------------------------------------------------------------------------
# 1. Metadata butir kuesioner (sesuai Tabel 3.x pada draft)
#    awalan  = potongan awal teks pernyataan di Google Form, dipakai untuk
#              mencocokkan kolom secara otomatis (tidak bergantung urutan kolom)
# ---------------------------------------------------------------------------
ITEMS = [
    # kode, modul, karakteristik, indikator, jenis, awalan teks pernyataan
    ("Q1", "KRS", "Effectiveness", "Task Completed", "Positif", "KRS saya dapat terselesaikan"),
    ("R1", "KRS", "Effectiveness", "Task Completed", "Negatif", "KRS saya sering tidak terselesaikan"),
    ("Q2", "KRS", "Effectiveness", "Objectives Achieved", "Positif", "Fitur yang tersedia pada KRS"),
    ("Q3", "KRS", "Effectiveness", "Errors in Task", "Positif", "KRS saya pada sistem sesuai"),
    ("Q4", "KRS", "Efficiency", "Task Time", "Positif", "Sistem menampilkan informasi KRS"),
    ("Q5", "KRS", "Efficiency", "Unnecessary Actions", "Positif", "Proses terkait KRS pada SIA"),
    ("Q6", "KRS", "Efficiency", "Fatigue", "Positif", "Proses terkait KRS melalui sistem"),
    ("Q7", "KRS", "Satisfaction", "User Trust", "Positif", "Saya percaya SIA secara umum"),
    ("Q8", "KRS", "Freedom from Risk", "Economic Risk Mitigation", "Positif", "Saya yakin data KRS saya"),
    ("Q9", "KRS", "Context Coverage", "Flexible Context & Proficiency Independence", "Positif", "Saya bisa mengakses dan memeriksa KRS"),
    ("R5", "KRS", "Context Coverage", "Flexible Context & Proficiency Independence", "Negatif", "Saya kesulitan mengakses"),
    ("Q10", "Nilai", "Effectiveness", "Task Completed", "Positif", "Saya dapat melihat nilai akhir"),
    ("Q11", "Nilai", "Efficiency", "Task Time", "Positif", "Waktu yang saya perlukan untuk melihat nilai"),
    ("Q12", "Nilai", "Satisfaction", "User Trust", "Positif", "Saya percaya bahwa nilai akademik"),
    ("R3", "Nilai", "Satisfaction", "User Trust", "Negatif", "Saya merasa ragu"),
    ("Q13", "Nilai", "Satisfaction", "Physical Comfort", "Positif", "Tampilan transkrip nilai"),
    ("Q14", "Nilai", "Freedom from Risk", "Economic Risk Mitigation", "Positif", "Saya yakin kesalahan input nilai"),
    ("Q15", "Nilai", "Context Coverage", "Flexible Context of Use", "Positif", "Saya bisa mengunduh transkrip"),
    ("Q16", "Jadwal Perkuliahan", "Effectiveness", "Task Completed", "Positif", "Saya dapat menyelesaikan pencarian"),
    ("Q17", "Jadwal Perkuliahan", "Efficiency", "Task Time", "Positif", "Saya tidak perlu waktu lama"),
    ("R2", "Jadwal Perkuliahan", "Efficiency", "Task Time", "Negatif", "Saya membutuhkan waktu cukup lama"),
    ("Q18", "Jadwal Perkuliahan", "Efficiency", "Unnecessary Actions", "Positif", "Semua tindakan yang saya lakukan"),
    ("Q19", "Jadwal Perkuliahan", "Satisfaction", "Overall Satisfaction", "Positif", "Secara keseluruhan, fitur Jadwal"),
    ("Q20", "Jadwal Perkuliahan", "Freedom from Risk", "Economic Risk Mitigation", "Positif", "Saya yakin jadwal yang ditampilkan"),
    ("Q21", "Jadwal Perkuliahan", "Context Coverage", "Context Completeness", "Positif", "Fitur jadwal perkuliahan menyediakan"),
    ("Q22", "Pembayaran", "Effectiveness", "Task Completed", "Positif", "Saya dapat menyelesaikan pembayaran"),
    ("Q23", "Pembayaran", "Satisfaction", "Feature Utilization", "Positif", "Fitur-fitur yang tersedia dalam pembayaran"),
    ("Q24", "Pembayaran", "Efficiency", "Task Time", "Positif", "Saya dapat melihat informasi pembayaran"),
    ("Q25", "Pembayaran", "Freedom from Risk", "Economic Risk Mitigation", "Positif", "Saya yakin tidak akan mengalami kesalahan tagihan"),
    ("R4", "Pembayaran", "Freedom from Risk", "Economic Risk Mitigation", "Negatif", "Saya khawatir akan mengalami"),
    ("Q26", "Pembayaran", "Context Coverage", "Context Completeness", "Positif", "Fitur pembayaran/tagihan menyediakan"),
]
ITEM_META = pd.DataFrame(ITEMS, columns=["kode", "modul", "karakteristik", "indikator", "jenis", "awalan"])

ATTENTION = {  # kode: (awalan, jawaban yang diminta)
    "AC1": ("Untuk memastikan Anda membaca", 4),   # Setuju
    "AC2": ("Sebagai tanda Anda mengisi", 1),      # Sangat Tidak Setuju
}

PROFILE = {  # nama pendek: awalan judul kolom
    "timestamp": "Timestamp",
    "cara_krs": "Bagaimana proses pengisian KRS",
    "masalah": "Apa masalah",
    "pengalaman": "Apa pengalaman",
    "nama": "Nama",
    "kampus": "Perguruan Tinggi",
    "jenis_kelamin": "Jenis Kelamin",
    "prodi": "Program Studi",
    "semester": "Semester",
    "frekuensi": "Seberapa sering",
    "modul_favorit": "Modul/Fitur",
    "perangkat": "Perangkat",
}

FEATURES = ITEM_META["kode"].tolist()
NEGATIVE = ITEM_META.loc[ITEM_META.jenis == "Negatif", "kode"].tolist()
CHARACTERISTICS = ["Effectiveness", "Efficiency", "Satisfaction", "Freedom from Risk", "Context Coverage"]
MODULES = ["KRS", "Nilai", "Jadwal Perkuliahan", "Pembayaran"]
CLASSES = ["Rendah", "Sedang", "Tinggi"]
CHAR_ITEMS = {c: ITEM_META.loc[ITEM_META.karakteristik == c, "kode"].tolist() for c in CHARACTERISTICS}

# Normalisasi nama kampus (isian bebas Google Form)
KAMPUS_MAP = {
    "umsu": "Universitas Muhammadiyah Sumatera Utara",
    "usu": "Universitas Sumatera Utara",
    "uinsa": "UIN Sunan Ampel Surabaya",
    "uinsu": "UIN Sumatera Utara", "uin sumut": "UIN Sumatera Utara",
    "universitas islam negeri sumatera utara": "UIN Sumatera Utara",
    "umm": "Universitas Muhammadiyah Malang",
    "satya terra bhinneka": "Universitas Satya Terra Bhinneka",
    "uniska": "Universitas Islam Kalimantan MAB", "uniska mab": "Universitas Islam Kalimantan MAB",
    "poltekkes banjarmasin": "Poltekkes Kemenkes Banjarmasin",
    "telkom": "Telkom University",
    "fk umi": "Universitas Muslim Indonesia",
    "unibos": "Universitas Bosowa",
    "unhas": "Universitas Hasanuddin",
    "alauddin makassar": "UIN Alauddin Makassar", "uinam": "UIN Alauddin Makassar",
    "universitas islam negeri alauddin makassar": "UIN Alauddin Makassar",
    "uin alauddin makassar": "UIN Alauddin Makassar",
    "uns": "Universitas Sebelas Maret", "universitas sebelah maret": "Universitas Sebelas Maret",
    "unpad": "Universitas Padjadjaran",
    "uin syarif hidayatullah jakarta": "UIN Syarif Hidayatullah Jakarta",
    "sekolah tinggu agama islam negeri majene": "Sekolah Tinggi Agama Islam Negeri Majene",
    "iya": "Tidak teridentifikasi",
}

INTERPRETASI = [(1.00, 1.80, "Sangat Tidak Baik"), (1.81, 2.60, "Tidak Baik"),
                (2.61, 3.40, "Cukup"), (3.41, 4.20, "Baik"), (4.21, 5.00, "Sangat Baik")]


# ---------------------------------------------------------------------------
# 2. Memuat & menyiapkan data
# ---------------------------------------------------------------------------
def _find_col(columns, prefix):
    for c in columns:
        if str(c).strip().lower().startswith(prefix.lower()):
            return c
    raise KeyError(f"Kolom dengan awalan '{prefix}' tidak ditemukan")


def normalisasi_kampus(x):
    if pd.isna(x):
        return "Tidak teridentifikasi"
    s = " ".join(str(x).split())
    key = s.lower()
    if key in KAMPUS_MAP:
        return KAMPUS_MAP[key]
    s = s.title()
    for a, b in [("Uin ", "UIN "), ("Ipb ", "IPB "), ("Pln", "PLN"), ("Mab", "MAB")]:
        s = s.replace(a, b)
    return s


def load_raw(path_or_buffer) -> pd.DataFrame:
    """Baca file Excel Google Form dan ubah nama kolom menjadi kode singkat."""
    raw = pd.read_excel(path_or_buffer)
    rename = {}
    for _, r in ITEM_META.iterrows():
        rename[_find_col(raw.columns, r.awalan)] = r.kode
    for k, (pref, _) in ATTENTION.items():
        rename[_find_col(raw.columns, pref)] = k
    for k, pref in PROFILE.items():
        rename[_find_col(raw.columns, pref)] = k
    df = raw.rename(columns=rename)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["kampus_norm"] = df["kampus"].map(normalisasi_kampus)
    df.insert(0, "no_resp", np.arange(1, len(df) + 1))  # nomor urut responden asli
    return df


def filter_data(df, tanggal_akhir=None, filter_attention=False):
    out = df.copy()
    if tanggal_akhir is not None:
        out = out[out["timestamp"] < pd.Timestamp(tanggal_akhir) + pd.Timedelta(days=1)]
    if filter_attention:
        mask = np.ones(len(out), dtype=bool)
        for k, (_, jawab) in ATTENTION.items():
            mask &= (out[k] == jawab).to_numpy()
        out = out[mask]
    return out.reset_index(drop=True)


def recode(df):
    """Pengodean ulang butir negatif: X' = 6 - X (Persamaan 3.3)."""
    out = df.copy()
    for c in NEGATIVE:
        out[c] = 6 - out[c]
    return out


def interpretasi(x):
    x = round(float(x), 2)
    for lo, hi, lab in INTERPRETASI:
        if lo <= x <= hi:
            return lab
    return "-"


# ---------------------------------------------------------------------------
# 3. Uji instrumen
# ---------------------------------------------------------------------------
def r_tabel(n, alpha=0.05):
    dfree = n - 2
    t = stats.t.ppf(1 - alpha / 2, dfree)
    return t / np.sqrt(dfree + t ** 2)


def uji_validitas(dr):
    """Korelasi Pearson tiap butir (sudah dikode ulang) dengan skor total 31 butir."""
    total = dr[FEATURES].sum(axis=1)
    rt = r_tabel(len(dr))
    rows = []
    for c in CHARACTERISTICS:
        for it in CHAR_ITEMS[c]:
            r, p = stats.pearsonr(dr[it], total)
            rows.append([c, it, r, rt, p, "Valid" if r > rt else "Tidak Valid"])
    return pd.DataFrame(rows, columns=["Variabel", "Item", "r Hitung", "r Tabel", "p-value", "Keterangan"])


def cronbach_alpha(x: pd.DataFrame):
    k = x.shape[1]
    return k / (k - 1) * (1 - x.var(ddof=1).sum() / x.sum(axis=1).var(ddof=1))


def uji_reliabilitas(dr, batas=0.60):
    rows = []
    for c in CHARACTERISTICS:
        a = cronbach_alpha(dr[CHAR_ITEMS[c]])
        rows.append([c, len(CHAR_ITEMS[c]), a, batas, "Reliabel" if a >= batas else "Tidak Reliabel"])
    return pd.DataFrame(rows, columns=["Variabel", "Jumlah Butir", "Cronbach's Alpha", "Parameter", "Keterangan"])


# ---------------------------------------------------------------------------
# 4. Analisis deskriptif per modul
# ---------------------------------------------------------------------------
def deskriptif_modul(dr, modul):
    meta = ITEM_META[ITEM_META.modul == modul]
    rows = []
    for (kar, ind), g in meta.groupby(["karakteristik", "indikator"], sort=False):
        skor = dr[g.kode.tolist()].to_numpy().mean()
        rows.append([kar, ind, ", ".join(g.kode), skor, interpretasi(skor)])
    out = pd.DataFrame(rows, columns=["Karakteristik", "Indikator", "Butir", "Skor Rata-rata", "Interpretasi"])
    out["Karakteristik"] = pd.Categorical(out["Karakteristik"], CHARACTERISTICS, ordered=True)
    return out.sort_values("Karakteristik", kind="stable").reset_index(drop=True)


def rata_modul(dr, modul):
    """Skor rata-rata modul = rata-rata seluruh butir pada modul tersebut."""
    return float(dr[ITEM_META.loc[ITEM_META.modul == modul, "kode"]].to_numpy().mean())


# ---------------------------------------------------------------------------
# 5. Skor komposit & pelabelan kelas (M ± SD)
# ---------------------------------------------------------------------------
def skor_karakteristik(dr):
    return pd.DataFrame({c: dr[CHAR_ITEMS[c]].mean(axis=1) for c in CHARACTERISTICS})


def label_kelas(dr):
    S = dr[FEATURES].mean(axis=1)
    M, SD = S.mean(), S.std(ddof=1)
    lo, hi = M - SD, M + SD
    y = np.where(S < lo, "Rendah", np.where(S > hi, "Tinggi", "Sedang"))
    return S, pd.Series(y, index=dr.index, name="kelas"), {"M": M, "SD": SD, "batas_bawah": lo, "batas_atas": hi}


# ---------------------------------------------------------------------------
# 6. Pemodelan Random Forest + SMOTE
# ---------------------------------------------------------------------------
PARAM_GRID = {
    "rf__n_estimators": [100, 200, 500],
    "rf__max_depth": [None, 10, 20],
    "rf__min_samples_split": [2, 5],
}


def _smote_k(y_train, n_splits):
    """k_neighbors SMOTE yang aman: kelas terkecil di setiap lipatan CV harus > k."""
    min_count = pd.Series(y_train).value_counts().min()
    in_fold = int(np.floor(min_count * (n_splits - 1) / n_splits))
    return int(max(1, min(5, in_fold - 1)))


def build_pipeline(k_neighbors=5, random_state=42, **rf_params):
    return Pipeline([
        ("smote", SMOTE(k_neighbors=k_neighbors, random_state=random_state)),
        ("rf", RandomForestClassifier(max_features="sqrt", random_state=random_state, **rf_params)),
    ])


def train_model(X, y, test_size=0.2, random_state=42, n_splits=5, param_grid=None, n_jobs=-1):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
    k = _smote_k(y_tr, n_splits)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    grid = GridSearchCV(build_pipeline(k, random_state), param_grid or PARAM_GRID, cv=cv,
                        scoring="f1_macro", n_jobs=n_jobs, return_train_score=False)
    grid.fit(X_tr, y_tr)
    best = grid.best_estimator_

    # cross-validation model terbaik pada data latih (mean ± SD, Persamaan 2.7-2.8)
    cvres = cross_validate(best, X_tr, y_tr, cv=cv, n_jobs=n_jobs,
                           scoring={"accuracy": "accuracy", "precision": "precision_macro",
                                    "recall": "recall_macro", "f1": "f1_macro"})
    cv_summary = pd.DataFrame({m: [cvres[f"test_{m}"].mean(), cvres[f"test_{m}"].std(ddof=1)]
                               for m in ["accuracy", "precision", "recall", "f1"]},
                              index=["mean", "sd"]).T

    y_pred = best.predict(X_te)
    smote_counts = pd.Series(best.named_steps["smote"].fit_resample(X_tr, y_tr)[1]).value_counts()
    return {
        "X_train": X_tr, "X_test": X_te, "y_train": y_tr, "y_test": y_te, "y_pred": y_pred,
        "grid": grid, "model": best, "k_neighbors": k, "cv_summary": cv_summary,
        "smote_counts": smote_counts,
    }


def evaluasi(y_true, y_pred):
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=CLASSES), index=CLASSES, columns=CLASSES)
    rep = pd.DataFrame(classification_report(y_true, y_pred, labels=CLASSES, output_dict=True,
                                             zero_division=0)).T
    ringkas = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (makro)": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall (makro)": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1-score (makro)": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    return cm, rep, ringkas


def feature_importance(model, X_test, y_test, n_repeats=30, random_state=42, n_jobs=-1):
    rf = model.named_steps["rf"]
    gini = pd.Series(rf.feature_importances_, index=FEATURES, name="Gini")
    perm = permutation_importance(model, X_test, y_test, n_repeats=n_repeats, scoring="f1_macro",
                                  random_state=random_state, n_jobs=n_jobs)
    imp = pd.DataFrame({"Gini": gini, "Permutation": perm.importances_mean,
                        "Permutation SD": perm.importances_std}, index=FEATURES)
    imp = imp.join(ITEM_META.set_index("kode")[["modul", "karakteristik", "indikator"]])
    # kepentingan karakteristik = rata-rata kepentingan butir (Persamaan 2.22)
    per_char = imp.groupby("karakteristik")[["Gini", "Permutation"]].mean().reindex(CHARACTERISTICS)
    return imp, per_char
