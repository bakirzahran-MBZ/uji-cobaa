"""
Dashboard Hasil Penelitian
Klasifikasi Quality in Use Sistem Informasi Akademik (ISO/IEC 25010) dengan Random Forest + SMOTE
Jalankan:  streamlit run app.py
(Versi tampilan asli disimpan sebagai app_backup_asli.py)
"""
from pathlib import Path
import datetime as dt
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import qiu_core as q

st.set_page_config(page_title="Quality in Use ISO/IEC 25010:2011 SIA", page_icon="🎓", layout="wide")

# ---------------------------------------------------------------------------
# Gaya visual
# ---------------------------------------------------------------------------
NAVY, BLUE, SKY, ORANGE, TEAL, GOLD, ROSE = "#123a63", "#1f6fb2", "#8fbce6", "#e07b39", "#1b998b", "#d9a21b", "#c8553d"
KELAS_WARNA = {"Rendah": "#c8553d", "Sedang": "#e3a72f", "Tinggi": "#1b998b"}
KAR_WARNA = [BLUE, ORANGE, TEAL, GOLD, "#8e6cc0"]
FONT = "Segoe UI, Inter, Arial, sans-serif"
DEFAULT_DATA = Path(__file__).parent / "data_kuesioner.xlsx"
# Hasil model yang sudah dilatih di laptop (pengaturan default) -> angka identik dengan notebook,
# dan server Streamlit Cloud (RAM 1 GB) tidak perlu melatih ulang.
PRECOMPUTED = Path(__file__).parent / "hasil_model.joblib"
N_JOBS = 1 if Path("/mount/src").exists() else -1   # Streamlit Cloud: 1 proses agar hemat memori
PLOT_CONFIG = {"displaylogo": False,
               "toImageButtonOptions": {"format": "png", "scale": 3, "filename": "gambar_hasil_penelitian"}}

st.markdown(f"""
<style>
html, body, [class*="css"] {{ font-family: {FONT}; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1400px; }}
.hero {{ background: linear-gradient(120deg, {NAVY} 0%, {BLUE} 100%); color: #fff; border-radius: 16px;
        padding: 26px 32px; margin-bottom: 18px; box-shadow: 0 6px 20px rgba(18,58,99,.18); }}
.hero h1 {{ color: #fff; font-size: 1.85rem; margin: 0 0 6px 0; line-height: 1.25; }}
.hero p {{ color: #dbe7f5; margin: 0; font-size: 1rem; }}
.chip {{ display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
        color: #fff; border-radius: 999px; padding: 3px 12px; margin: 12px 6px 0 0; font-size: .82rem; }}
.kpi {{ background: #fff; border: 1px solid #e3e8f0; border-radius: 14px; padding: 14px 16px; height: 100%;
       box-shadow: 0 2px 8px rgba(16,42,67,.05); border-top: 4px solid {BLUE}; }}
.kpi .lab {{ color: #5b6b7f; font-size: .78rem; text-transform: uppercase; letter-spacing: .04em; font-weight: 600; }}
.kpi .val {{ color: {NAVY}; font-size: 1.7rem; font-weight: 700; margin-top: 4px; line-height: 1.2; }}
.kpi .sub {{ color: #6b7a8c; font-size: .82rem; margin-top: 2px; }}
.sec {{ border-left: 5px solid {BLUE}; padding: 2px 0 2px 12px; margin: 22px 0 8px 0; }}
.sec h3 {{ margin: 0; color: {NAVY}; font-size: 1.25rem; }}
.sec p {{ margin: 2px 0 0 0; color: #5b6b7f; font-size: .92rem; }}
.cap-fig {{ text-align: center; font-size: .9rem; color: #33475b; margin: -6px 0 14px 0; }}
.cap-tab {{ text-align: center; font-size: .9rem; color: #33475b; margin: 8px 0 6px 0; }}
.cap-fig b, .cap-tab b {{ color: {NAVY}; }}
.interp {{ background: #f0f6fc; border: 1px solid #cfe0f3; border-left: 5px solid {BLUE}; border-radius: 10px;
          padding: 14px 18px; margin: 10px 0 18px 0; color: #1f2a37; line-height: 1.65; text-align: justify; }}
.interp .t {{ font-weight: 700; color: {NAVY}; margin-bottom: 4px; display: block; }}
.concl {{ background: #fff; border: 1px solid #e3e8f0; border-radius: 12px; padding: 16px 20px; margin-bottom: 12px;
         line-height: 1.7; text-align: justify; }}
.concl .no {{ display: inline-block; background: {NAVY}; color: #fff; border-radius: 999px; width: 26px; height: 26px;
             text-align: center; line-height: 26px; font-weight: 700; margin-right: 8px; }}
.badge {{ display: inline-block; border-radius: 6px; padding: 1px 8px; font-size: .8rem; font-weight: 600; color: #fff; }}
div[data-testid="stTabs"] button p {{ font-size: .95rem; font-weight: 600; }}
div[data-testid="stTabs"] [data-baseweb="tab-list"] {{ gap: 4px; flex-wrap: wrap; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid #e3e8f0; }}
div[data-testid="stMetric"] {{ background: #fff; border: 1px solid #e3e8f0; border-radius: 12px; padding: 10px 14px; }}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Fungsi bantu tampilan
# ---------------------------------------------------------------------------
def angka(x, d=2):
    """Format angka gaya Indonesia (koma desimal)."""
    return f"{x:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")


def persen(x, d=2):
    return angka(x * 100, d) + "%"


class Penomoran:
    """Nomor Gambar/Tabel berurutan (format Bab IV: 4.1, 4.2, ...)."""
    def __init__(self, bab=4):
        self.bab, self.g, self.t = bab, 0, 0

    def gambar(self, judul):
        self.g += 1
        st.markdown(f"<div class='cap-fig'><b>Gambar {self.bab}.{self.g}</b> {judul}</div>", unsafe_allow_html=True)

    def tabel(self, judul):
        self.t += 1
        st.markdown(f"<div class='cap-tab'><b>Tabel {self.bab}.{self.t}</b> {judul}</div>", unsafe_allow_html=True)


def seksi(judul, ket=""):
    st.markdown(f"<div class='sec'><h3>{judul}</h3>{f'<p>{ket}</p>' if ket else ''}</div>", unsafe_allow_html=True)


def interpretasi_box(teks, judul="Interpretasi hasil"):
    st.markdown(f"<div class='interp'><span class='t'>📝 {judul}</span>{teks}</div>", unsafe_allow_html=True)


def kpi(col, label, nilai, sub="", warna=BLUE):
    col.markdown(f"<div class='kpi' style='border-top-color:{warna}'><div class='lab'>{label}</div>"
                 f"<div class='val' style='font-size:{'1.7rem' if len(str(nilai)) <= 9 else '1.2rem'}'>{nilai}</div><div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


def gaya(fig, tinggi=380, legend_bawah=False):
    fig.update_layout(template="plotly_white", height=tinggi, font=dict(family=FONT, size=13, color="#1f2a37"),
                      margin=dict(l=10, r=20, t=30, b=10), paper_bgcolor="white", plot_bgcolor="white",
                      hoverlabel=dict(font_family=FONT))
    if fig.layout.title.text:
        fig.update_layout(title_font=dict(size=15, color=NAVY))
    else:
        fig.update_layout(title_text="")
    fig.update_xaxes(gridcolor="#eef1f5", zerolinecolor="#d5dbe3", linecolor="#c9d1dc")
    fig.update_yaxes(gridcolor="#eef1f5", zerolinecolor="#d5dbe3", linecolor="#c9d1dc")
    if legend_bawah:
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.18, x=0.5, xanchor="center", title=""))
    return fig


def tampil(fig, tinggi=380, legend_bawah=False):
    st.plotly_chart(gaya(fig, tinggi, legend_bawah), width="stretch", config=PLOT_CONFIG)


def warna_interpretasi(v):
    peta = {"Sangat Baik": "#d6f0ea", "Baik": "#e3effa", "Cukup": "#fcf1d6", "Tidak Baik": "#f8dfd9",
            "Sangat Tidak Baik": "#f3c9c0", "Valid": "#d6f0ea", "Reliabel": "#d6f0ea",
            "Tidak Valid": "#f8dfd9", "Tidak Reliabel": "#f8dfd9"}
    return f"background-color: {peta[v]}" if v in peta else ""


# ---------------------------------------------------------------------------
# Data & model (di-cache)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Membaca data kuesioner…")
def load(file_bytes):
    return q.load_raw(io.BytesIO(file_bytes))


@st.cache_resource(max_entries=1, show_spinner="Menyiapkan model Random Forest (grid search + 5-fold cross-validation)…")
def run_model(_X, _y, key, test_size, random_state, pakai_tersimpan):
    if pakai_tersimpan and PRECOMPUTED.exists():
        import joblib
        return joblib.load(PRECOMPUTED)
    res = q.train_model(_X, _y, test_size=test_size, random_state=random_state, n_jobs=N_JOBS)
    imp, per_char = q.feature_importance(res["model"], res["X_test"], res["y_test"], n_jobs=N_JOBS)
    return res, imp, per_char


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.markdown(f"""
<div style='background:linear-gradient(135deg,{NAVY},{BLUE});color:#fff;border-radius:12px;padding:14px 16px;margin-bottom:10px'>
<div style='font-size:.72rem;letter-spacing:.1em;color:#bcd3ec;font-weight:700'>DASHBOARD SKRIPSI</div>
<div style='font-weight:700;font-size:1.02rem;line-height:1.35;margin-top:2px'>Quality in Use ISO/IEC 25010:2011<br>Sistem Informasi Akademik</div>
</div>""", unsafe_allow_html=True)
st.sidebar.markdown("""
**Cara membaca dashboard**
1. **Ringkasan** – gambaran umum hasil
2. **Responden** & **Uji Instrumen** – profil data dan kelayakan kuesioner
3. **Analisis Deskriptif** – skor tiap modul SIA
4. **Pelabelan**, **Model** & **Feature Importance** – hasil Random Forest
5. **Kesimpulan & Unduh** – ringkasan temuan dan tabel Excel
""")
cfg = st.sidebar.expander("⚙️ Pengaturan lanjutan (peneliti)", expanded=False)
up = cfg.file_uploader("Unggah file Excel Google Form (opsional)", type=["xlsx"])
if up is not None:
    raw_bytes = up.getvalue()
elif DEFAULT_DATA.exists():
    raw_bytes = DEFAULT_DATA.read_bytes()
else:
    st.info("Unggah file Excel hasil Google Form (atau simpan sebagai `data_kuesioner.xlsx` di folder yang sama dengan app.py).")
    st.stop()

df_all = load(raw_bytes)
tmin, tmax = df_all.timestamp.min().date(), df_all.timestamp.max().date()

pakai_batas = cfg.checkbox("Batasi periode pengisian", value=False,
                           help="Default: seluruh 325 responden. Centang untuk membatasi tanggal "
                                "(mis. 20 Nov 2026 = 267 responden seperti draft Bab III).")
tgl_akhir = None
if pakai_batas:
    default_end = min(max(dt.date(2026, 11, 20), tmin), tmax)
    tgl_akhir = cfg.date_input("Tanggal akhir", value=default_end, min_value=tmin, max_value=tmax)
filter_ac = cfg.checkbox("Hanya responden yang lolos attention check", value=False,
                         help="AC1 = Setuju (4) dan AC2 = Sangat Tidak Setuju (1)")
test_size = cfg.slider("Proporsi data uji", 0.1, 0.4, 0.2, 0.05)
random_state = cfg.number_input("random_state", value=42, step=1)
bab = cfg.number_input("Nomor bab untuk penomoran Gambar/Tabel", value=4, min_value=1, max_value=9, step=1)

df = q.filter_data(df_all, tgl_akhir, filter_ac)
if len(df) < 30:
    st.error(f"Hanya {len(df)} responden setelah filter — terlalu sedikit untuk pemodelan.")
    st.stop()

dr = q.recode(df)
S, y, batas = q.label_kelas(dr)
dr["skor_komposit"], dr["kelas"] = S, y
X = dr[q.FEATURES]
key = (len(df), str(tgl_akhir), filter_ac, test_size, int(random_state), hash(raw_bytes))
pengaturan_default = (up is None and not pakai_batas and not filter_ac
                      and abs(test_size - 0.2) < 1e-9 and int(random_state) == 42)
res, imp, per_char = run_model(X, y, key, test_size, int(random_state), pengaturan_default)
cm, rep, ringkas = q.evaluasi(res["y_test"], res["y_pred"])

lolos = ((df_all.AC1 == 4) & (df_all.AC2 == 1))
st.sidebar.markdown("---")
st.sidebar.markdown("**Informasi data**")
st.sidebar.caption(f"File: **{len(df_all)}** baris · {tmin:%d %b %Y} – {tmax:%d %b %Y}")
st.sidebar.caption(f"Dianalisis: **{len(df)}** responden")
st.sidebar.caption(f"Lolos attention check (seluruh file): **{int(lolos.sum())}** dari {len(df_all)}")
st.sidebar.markdown("---")
st.sidebar.info("💡 Setiap grafik bisa diunduh sebagai PNG resolusi tinggi untuk naskah skripsi: "
                "arahkan kursor ke grafik, lalu klik ikon kamera 📷.")

N = Penomoran(int(bab))

# ---------------------------------------------------------------------------
# Hitungan yang dipakai di banyak tempat
# ---------------------------------------------------------------------------
val = q.uji_validitas(dr)
rel = q.uji_reliabilitas(dr)
mod = pd.DataFrame([[m, q.rata_modul(dr, m)] for m in q.MODULES], columns=["Modul", "Skor Rata-rata"])
mod["Interpretasi"] = mod["Skor Rata-rata"].map(q.interpretasi)
n_kampus = df.kampus_norm[df.kampus_norm != "Tidak teridentifikasi"].nunique()
vc_kelas = y.value_counts().reindex(q.CLASSES).fillna(0).astype(int)
bp = {k.replace("rf__", ""): v for k, v in res["grid"].best_params_.items()}
kar_top_gini, kar_top_perm = per_char["Gini"].idxmax(), per_char["Permutation"].idxmax()
y_test_s = pd.Series(np.asarray(res["y_test"]), index=res["X_test"].index)
salah = res["X_test"].index[y_test_s.values != res["y_pred"]]
heat = pd.DataFrame({m: {c: dr[q.ITEM_META.query("modul == @m and karakteristik == @c").kode].to_numpy().mean()
                         if len(q.ITEM_META.query("modul == @m and karakteristik == @c")) else np.nan
                         for c in q.CHARACTERISTICS} for m in q.MODULES})
skor_kar_total = q.skor_karakteristik(dr).mean().reindex(q.CHARACTERISTICS)

# ---------------------------------------------------------------------------
# Header & KPI
# ---------------------------------------------------------------------------
periode = f"{df.timestamp.min():%d %b %Y} – {df.timestamp.max():%d %b %Y}"
st.markdown(f"""
<div class='hero'>
  <div style='font-size:.85rem;letter-spacing:.12em;color:#bcd3ec;font-weight:700;margin-bottom:4px'>QUALITY IN USE · ISO/IEC 25010:2011 · SIA</div>
  <h1>🎓 Quality in Use ISO/IEC 25010:2011 Sistem Informasi Akademik (SIA)</h1>
  <p>Klasifikasi kualitas penggunaan SIA menggunakan algoritma Random Forest dengan penyeimbangan data SMOTE</p>
  <span class='chip'>ISO/IEC 25010:2011</span><span class='chip'>Random Forest + SMOTE</span>
  <span class='chip'>CRISP-DM</span><span class='chip'>n = {len(df)} responden</span><span class='chip'>Periode {periode}</span>
</div>""", unsafe_allow_html=True)

k = st.columns(6)
kpi(k[0], "Responden", f"{len(df)}", f"dari {n_kampus} perguruan tinggi", NAVY)
kpi(k[1], "Skor rata-rata", angka(batas["M"]), f"kategori <b>{q.interpretasi(batas['M'])}</b> (skala 1–5)", BLUE)
kpi(k[2], "Instrumen", f"{(val.Keterangan == 'Valid').sum()}/{len(val)}",
    f"butir valid · {(rel.Keterangan == 'Reliabel').sum()}/5 reliabel", TEAL)
kpi(k[3], "Accuracy", persen(ringkas["Accuracy"]), "pada data uji", ORANGE)
kpi(k[4], "F1-score makro", persen(ringkas["F1-score (makro)"]), "pada data uji", GOLD)
kpi(k[5], "Paling berpengaruh", kar_top_gini, "karakteristik (Gini importance)", "#8e6cc0")
st.write("")

tabs = st.tabs(["🏠 Ringkasan", "👥 Responden", "✅ Uji Instrumen", "📋 Analisis Deskriptif",
                "🏷️ Pelabelan & Data", "🌲 Model & Evaluasi", "⭐ Feature Importance",
                "🎯 Kesimpulan & Unduh", "🔮 Simulasi Prediksi"])

# ---------------------------------------------------------------------------
# 1. Ringkasan
# ---------------------------------------------------------------------------
with tabs[0]:
    seksi("Kerangka penelitian", "Alur penelitian mengikuti CRISP-DM; kualitas penggunaan diukur dengan lima karakteristik "
                                  "Quality in Use ISO/IEC 25010:2011 pada empat modul SIA.")
    langkah = [("1", "Business Understanding", "Menetapkan tujuan evaluasi Quality in Use SIA"),
               ("2", "Data Understanding", f"Kuesioner Likert 31 butir, {len(df)} responden"),
               ("3", "Data Preparation", "Uji validitas–reliabilitas, recode butir negatif, pelabelan M ± SD"),
               ("4", "Modeling", "Random Forest + SMOTE, grid search 5-fold CV"),
               ("5", "Evaluation", "Confusion matrix, accuracy, precision, recall, F1"),
               ("6", "Deployment", "Dashboard interaktif hasil penelitian")]
    st.markdown("<div style='display:flex;gap:8px;flex-wrap:wrap;margin:6px 0 4px 0'>" + "".join(
        f"<div style='flex:1;min-width:150px;background:#fff;border:1px solid #e3e8f0;border-radius:12px;padding:12px'>"
        f"<div style='display:inline-block;background:{NAVY};color:#fff;border-radius:999px;width:24px;height:24px;"
        f"text-align:center;line-height:24px;font-weight:700;font-size:.85rem'>{n}</div>"
        f"<div style='font-weight:700;color:{NAVY};margin-top:6px;font-size:.92rem'>{j}</div>"
        f"<div style='color:#5b6b7f;font-size:.82rem;margin-top:2px'>{d}</div></div>" for n, j, d in langkah)
        + "</div>", unsafe_allow_html=True)
    definisi = {"Effectiveness": "ketepatan dan kelengkapan pengguna mencapai tujuan",
                "Efficiency": "sumber daya (waktu, usaha) yang dikeluarkan untuk mencapai tujuan",
                "Satisfaction": "kepuasan, kepercayaan, dan kenyamanan pengguna",
                "Freedom from Risk": "kemampuan sistem mengurangi risiko ekonomi dan lainnya",
                "Context Coverage": "kemampuan digunakan dalam berbagai konteks penggunaan"}
    st.markdown("<div style='display:flex;gap:8px;flex-wrap:wrap;margin:4px 0 6px 0'>" + "".join(
        f"<div style='flex:1;min-width:170px;background:#fff;border:1px solid #e3e8f0;border-left:5px solid {w};"
        f"border-radius:10px;padding:10px 12px'><div style='font-weight:700;color:{NAVY};font-size:.9rem'>{k}</div>"
        f"<div style='color:#5b6b7f;font-size:.8rem'>{v} · {len(q.CHAR_ITEMS[k])} butir</div></div>"
        for (k, v), w in zip(definisi.items(), KAR_WARNA)) + "</div>", unsafe_allow_html=True)

    seksi("Gambaran umum hasil penelitian",
          "Ringkasan distribusi kelas kualitas penggunaan, skor per modul, dan peta skor karakteristik.")
    c1, c2 = st.columns(2)
    with c1:
        vc = vc_kelas.reset_index()
        vc.columns = ["Kelas", "Jumlah"]
        vc["Persen"] = vc.Jumlah / vc.Jumlah.sum() * 100
        fig = px.bar(vc, x="Kelas", y="Jumlah", color="Kelas", color_discrete_map=KELAS_WARNA,
                     text=vc.apply(lambda r: f"{r.Jumlah} ({angka(r.Persen, 1)}%)", axis=1))
        fig.update_traces(textposition="outside", marker_cornerradius=6, width=0.6)
        fig.update_layout(showlegend=False, yaxis_title="Jumlah responden", xaxis_title="Kelas kualitas penggunaan",
                          yaxis_range=[0, vc.Jumlah.max() * 1.18])
        tampil(fig, 370)
        N.gambar("Distribusi kelas kualitas penggunaan responden")
    with c2:
        fig = px.bar(mod, x="Skor Rata-rata", y="Modul", orientation="h", color="Modul",
                     color_discrete_sequence=[BLUE, ORANGE, TEAL, GOLD],
                     text=mod.apply(lambda r: f"{angka(r['Skor Rata-rata'])} ({r.Interpretasi})", axis=1))
        fig.update_traces(textposition="outside", marker_cornerradius=6)
        fig.update_layout(xaxis_range=[1, 5.6], yaxis_title="", xaxis_title="Skor rata-rata (skala 1–5)", showlegend=False)
        tampil(fig, 370)
        N.gambar("Skor rata-rata Quality in Use per modul SIA")

    fig = px.imshow(heat, text_auto=".2f", color_continuous_scale=["#f3f8fd", SKY, BLUE, NAVY], aspect="auto",
                    labels=dict(color="Skor", x="Modul", y="Karakteristik"))
    fig.update_traces(textfont=dict(size=14))
    tampil(fig, 340)
    N.gambar("Peta skor rata-rata karakteristik Quality in Use pada setiap modul SIA")

    mod_max, mod_min = mod.loc[mod["Skor Rata-rata"].idxmax()], mod.loc[mod["Skor Rata-rata"].idxmin()]
    hs = heat.stack()
    interpretasi_box(
        f"Dari <b>{len(df)}</b> responden, sebanyak <b>{vc_kelas['Sedang']}</b> responden "
        f"({angka(vc_kelas['Sedang'] / len(df) * 100, 1)}%) berada pada kelas <b>Sedang</b>, "
        f"<b>{vc_kelas['Rendah']}</b> ({angka(vc_kelas['Rendah'] / len(df) * 100, 1)}%) pada kelas <b>Rendah</b>, dan "
        f"<b>{vc_kelas['Tinggi']}</b> ({angka(vc_kelas['Tinggi'] / len(df) * 100, 1)}%) pada kelas <b>Tinggi</b>. "
        f"Skor rata-rata keseluruhan sebesar <b>{angka(batas['M'])}</b> termasuk kategori "
        f"<b>{q.interpretasi(batas['M'])}</b>. Modul dengan skor tertinggi adalah <b>{mod_max.Modul}</b> "
        f"({angka(mod_max['Skor Rata-rata'])}), sedangkan yang terendah adalah <b>{mod_min.Modul}</b> "
        f"({angka(mod_min['Skor Rata-rata'])}). Pada peta skor, nilai tertinggi terdapat pada "
        f"<b>{hs.idxmax()[0]}</b> modul <b>{hs.idxmax()[1]}</b> ({angka(hs.max())}) dan terendah pada "
        f"<b>{hs.idxmin()[0]}</b> modul <b>{hs.idxmin()[1]}</b> ({angka(hs.min())}). Model Random Forest "
        f"mampu mengklasifikasikan data uji dengan accuracy <b>{persen(ringkas['Accuracy'])}</b> dan F1-score makro "
        f"<b>{persen(ringkas['F1-score (makro)'])}</b>.")

# ---------------------------------------------------------------------------
# 2. Responden
# ---------------------------------------------------------------------------
with tabs[1]:
    seksi("Karakteristik responden", "Profil responden berdasarkan asal perguruan tinggi dan data demografis.")
    kampus = df.kampus_norm.value_counts().reset_index()
    kampus.columns = ["Perguruan Tinggi", "Jumlah"]
    kampus["Persentase (%)"] = (kampus.Jumlah / len(df) * 100).round(1)
    c1, c2 = st.columns([1.3, 1])
    with c1:
        top_n = st.slider("Tampilkan n perguruan tinggi teratas", 5, max(5, len(kampus)), min(10, len(kampus)))
        kk = kampus.head(top_n).iloc[::-1]
        fig = px.bar(kk, x="Jumlah", y="Perguruan Tinggi", orientation="h", text="Jumlah",
                     color_discrete_sequence=[BLUE])
        fig.update_traces(marker_cornerradius=5, textposition="outside")
        fig.update_layout(yaxis_title="", xaxis_title="Jumlah responden")
        tampil(fig, max(340, 30 * top_n))
        N.gambar(f"Sebaran responden berdasarkan perguruan tinggi ({top_n} teratas)")
    with c2:
        N.tabel("Jumlah responden per perguruan tinggi")
        st.dataframe(kampus, hide_index=True, width="stretch", height=max(340, 30 * top_n) - 10)

    pilihan = {"Jenis kelamin": "jenis_kelamin", "Semester": "semester", "Frekuensi penggunaan SIA": "frekuensi",
               "Perangkat akses": "perangkat", "Modul paling sering digunakan": "modul_favorit",
               "Cara pengisian KRS": "cara_krs"}
    seksi("Profil demografis", "Enam karakteristik responden (maksimal 6 kategori terbanyak per karakteristik).")
    frek_rows = []
    cols = st.columns(3)
    for i, (judul, col) in enumerate(pilihan.items()):
        vc = df[col].value_counts()
        for kat, j in vc.items():
            frek_rows.append([judul, kat, j, round(j / len(df) * 100, 1)])
        vc = vc.head(6).reset_index()
        vc.columns = ["Kategori", "Jumlah"]
        vc["Kategori"] = vc.Kategori.astype(str).str.slice(0, 38)
        vc["Label"] = vc.Jumlah.astype(str) + " (" + (vc.Jumlah / len(df) * 100).round(1).astype(str).str.replace(".", ",") + "%)"
        fig = px.bar(vc.iloc[::-1], x="Jumlah", y="Kategori", orientation="h", text="Label",
                     color_discrete_sequence=[KAR_WARNA[i % 5]], title=judul)
        fig.update_traces(marker_cornerradius=5, textposition="outside")
        fig.update_layout(yaxis_title="", xaxis_title="", xaxis_range=[0, vc.Jumlah.max() * 1.45])
        with cols[i % 3]:
            tampil(fig, 290)
    N.gambar("Karakteristik demografis responden")
    frek = pd.DataFrame(frek_rows, columns=["Karakteristik", "Kategori", "Jumlah", "Persentase (%)"])
    with st.expander("📄 Lihat tabel frekuensi lengkap karakteristik responden"):
        N.tabel("Distribusi frekuensi karakteristik responden")
        st.dataframe(frek, hide_index=True, width="stretch", height=400)

    seksi("Masalah yang paling sering dialami", "Jawaban pilihan ganda; satu responden dapat memilih lebih dari satu masalah.")
    masalah = (df["masalah"].dropna().astype(str).str.split(",").explode().str.strip()
               .loc[lambda s: s.str.len() > 2].value_counts().head(10).reset_index())
    masalah.columns = ["Masalah", "Jumlah"]
    fig = px.bar(masalah.iloc[::-1], x="Jumlah", y="Masalah", orientation="h", text="Jumlah",
                 color_discrete_sequence=[ORANGE])
    fig.update_traces(marker_cornerradius=5, textposition="outside")
    fig.update_layout(yaxis_title="", xaxis_title="Jumlah responden")
    tampil(fig, 400)
    N.gambar("Sepuluh masalah yang paling sering dialami responden saat menggunakan SIA")

    jk = df.jenis_kelamin.value_counts()
    sem = df.semester.value_counts()
    interpretasi_box(
        f"Responden penelitian berjumlah <b>{len(df)}</b> mahasiswa dari <b>{n_kampus}</b> perguruan tinggi. "
        f"Perguruan tinggi dengan responden terbanyak adalah <b>{kampus.iloc[0, 0]}</b> "
        f"({kampus.iloc[0, 1]} responden; {angka(kampus.iloc[0, 2], 1)}%). Berdasarkan jenis kelamin, responden "
        f"didominasi <b>{jk.index[0]}</b> ({jk.iloc[0]} orang; {angka(jk.iloc[0] / len(df) * 100, 1)}%), dan "
        f"semester terbanyak adalah <b>{sem.index[0]}</b> ({sem.iloc[0]} orang). Masalah yang paling sering "
        f"dialami responden adalah <b>{masalah.iloc[0, 0]}</b> ({masalah.iloc[0, 1]} responden).")

# ---------------------------------------------------------------------------
# 3. Uji instrumen
# ---------------------------------------------------------------------------
with tabs[2]:
    seksi("Uji validitas (korelasi Pearson item–total)",
          f"Butir dinyatakan valid jika r hitung > r tabel (α = 0,05; n = {len(dr)}; r tabel = {angka(val['r Tabel'].iloc[0], 3)}).")
    fig = px.bar(val, x="Item", y="r Hitung", color="Variabel", color_discrete_sequence=KAR_WARNA,
                 hover_data={"r Hitung": ":.3f", "Keterangan": True})
    fig.add_hline(y=val["r Tabel"].iloc[0], line_dash="dash", line_color=ROSE, line_width=2,
                  annotation_text=f"r tabel = {angka(val['r Tabel'].iloc[0], 3)}", annotation_font_color=ROSE)
    fig.update_traces(marker_cornerradius=3)
    fig.update_layout(yaxis_title="r hitung", xaxis_title="Butir pernyataan", yaxis_range=[0, 1])
    tampil(fig, 400, legend_bawah=True)
    N.gambar("Hasil uji validitas butir pernyataan")
    N.tabel("Hasil uji validitas instrumen")
    st.dataframe(val.style.format({"r Hitung": "{:.3f}", "r Tabel": "{:.3f}", "p-value": "{:.2e}"})
                 .map(warna_interpretasi, subset=["Keterangan"]), hide_index=True, width="stretch", height=320)

    seksi("Uji reliabilitas (Cronbach's Alpha)", "Variabel dinyatakan reliabel jika α ≥ 0,60.")
    c1, c2 = st.columns([1.1, 1])
    with c1:
        fig = px.bar(rel, x="Cronbach's Alpha", y="Variabel", orientation="h", color="Variabel",
                     color_discrete_sequence=KAR_WARNA, text=rel["Cronbach's Alpha"].map(lambda v: angka(v, 3)))
        fig.add_vline(x=0.6, line_dash="dash", line_color=ROSE, line_width=2, annotation_text="batas 0,60",
                      annotation_font_color=ROSE)
        fig.update_traces(marker_cornerradius=5, textposition="outside")
        fig.update_layout(xaxis_range=[0, 1], yaxis_title="", showlegend=False)
        tampil(fig, 320)
        N.gambar("Nilai Cronbach's Alpha setiap variabel")
    with c2:
        N.tabel("Hasil uji reliabilitas instrumen")
        st.dataframe(rel.style.format({"Cronbach's Alpha": "{:.3f}", "Parameter": "{:.2f}"})
                     .map(warna_interpretasi, subset=["Keterangan"]), hide_index=True, width="stretch")

    n_valid = (val.Keterangan == "Valid").sum()
    interpretasi_box(
        f"Hasil uji validitas menunjukkan <b>{n_valid} dari {len(val)}</b> butir pernyataan valid, dengan nilai "
        f"r hitung berkisar antara <b>{angka(val['r Hitung'].min(), 3)}</b> ({val.loc[val['r Hitung'].idxmin(), 'Item']}) "
        f"hingga <b>{angka(val['r Hitung'].max(), 3)}</b> ({val.loc[val['r Hitung'].idxmax(), 'Item']}), "
        f"seluruhnya {'lebih besar dari' if n_valid == len(val) else 'dibandingkan'} r tabel "
        f"{angka(val['r Tabel'].iloc[0], 3)}. Uji reliabilitas menghasilkan nilai Cronbach's Alpha antara "
        f"<b>{angka(rel['Cronbach' + chr(39) + 's Alpha'].min(), 3)}</b> "
        f"({rel.loc[rel[chr(39).join(['Cronbach', 's Alpha'])].idxmin(), 'Variabel']}) hingga "
        f"<b>{angka(rel['Cronbach' + chr(39) + 's Alpha'].max(), 3)}</b> "
        f"({rel.loc[rel[chr(39).join(['Cronbach', 's Alpha'])].idxmax(), 'Variabel']}), sehingga "
        f"<b>{(rel.Keterangan == 'Reliabel').sum()} dari 5</b> variabel dinyatakan reliabel (α ≥ 0,60). "
        f"Dengan demikian instrumen layak digunakan untuk tahap analisis selanjutnya.")

# ---------------------------------------------------------------------------
# 4. Deskriptif per modul
# ---------------------------------------------------------------------------
with tabs[3]:
    seksi("Analisis deskriptif per karakteristik",
          "Skor rata-rata lima karakteristik Quality in Use (seluruh modul) dan kriteria interpretasinya.")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        sk = skor_kar_total.reset_index()
        sk.columns = ["Karakteristik", "Skor"]
        fig = px.bar(sk, x="Skor", y="Karakteristik", orientation="h", color="Karakteristik",
                     color_discrete_sequence=KAR_WARNA,
                     text=sk.Skor.map(lambda v: f"{angka(v)} ({q.interpretasi(v)})"))
        fig.update_traces(marker_cornerradius=5, textposition="outside")
        fig.update_layout(xaxis_range=[1, 5.6], yaxis_title="", xaxis_title="Skor rata-rata (1–5)", showlegend=False,
                          yaxis_categoryorder="total ascending")
        tampil(fig, 320)
        N.gambar("Skor rata-rata setiap karakteristik Quality in Use")
    with c2:
        N.tabel("Kriteria interpretasi skor rata-rata")
        st.dataframe(pd.DataFrame([[f"{angka(lo)} – {angka(hi)}", lab] for lo, hi, lab in q.INTERPRETASI],
                                  columns=["Rentang skor", "Interpretasi"]), hide_index=True, width="stretch")

    seksi("Analisis deskriptif per modul SIA", "Pilih modul untuk melihat skor setiap indikator.")
    modul = st.radio("Pilih modul SIA", q.MODULES, horizontal=True, label_visibility="collapsed")
    t = q.deskriptif_modul(dr, modul)
    rata = q.rata_modul(dr, modul)
    c = st.columns(3)
    kpi(c[0], f"Skor rata-rata modul {modul}", angka(rata), q.interpretasi(rata), NAVY)
    kpi(c[1], "Indikator tertinggi", angka(t["Skor Rata-rata"].max()), t.loc[t["Skor Rata-rata"].idxmax(), "Indikator"], TEAL)
    kpi(c[2], "Indikator terendah", angka(t["Skor Rata-rata"].min()), t.loc[t["Skor Rata-rata"].idxmin(), "Indikator"], ROSE)
    st.write("")
    t["Label"] = t["Indikator"] + " (" + t["Butir"] + ")"
    fig = px.bar(t.iloc[::-1], x="Skor Rata-rata", y="Label", orientation="h", color="Karakteristik",
                 color_discrete_map=dict(zip(q.CHARACTERISTICS, KAR_WARNA)),
                 text=t.iloc[::-1]["Skor Rata-rata"].map(angka), hover_data=["Butir", "Interpretasi"])
    fig.add_vline(x=4.21, line_dash="dot", line_color="#7a8899", annotation_text="Sangat Baik ≥ 4,21")
    fig.update_traces(marker_cornerradius=5, textposition="outside")
    fig.update_layout(xaxis_range=[1, 5.3], yaxis_title="", xaxis_title="Skor rata-rata (1–5)")
    tampil(fig, max(320, 48 * len(t)), legend_bawah=True)
    N.gambar(f"Skor rata-rata indikator pada modul {modul}")
    N.tabel(f"Hasil analisis deskriptif modul {modul}")
    st.dataframe(t.drop(columns="Label").style.format({"Skor Rata-rata": "{:.2f}"})
                 .map(warna_interpretasi, subset=["Interpretasi"]), hide_index=True, width="stretch")

    seksi("Sebaran jawaban per butir", "Persentase jawaban setelah butir negatif dikodekan ulang (1 = STS … 5 = SS).")
    kode = q.ITEM_META.loc[q.ITEM_META.modul == modul, "kode"].tolist()
    dist = (dr[kode].apply(lambda s: s.value_counts(normalize=True)).reindex([1, 2, 3, 4, 5]).fillna(0).T * 100)
    dist.columns = ["Sangat Tidak Setuju", "Tidak Setuju", "Netral", "Setuju", "Sangat Setuju"]
    fig = go.Figure()
    for col, warna in zip(dist.columns, ["#c8553d", "#eba48f", "#d9dee5", "#8fbce6", "#1f6fb2"]):
        fig.add_bar(y=dist.index, x=dist[col], name=col, orientation="h", marker_color=warna,
                    marker_line_color="white", marker_line_width=1.5,
                    text=[f"{v:.0f}%" if v >= 6 else "" for v in dist[col]], textposition="inside",
                    hovertemplate="%{y} · " + col + ": %{x:.1f}%<extra></extra>")
    fig.update_layout(barmode="stack", xaxis_title="Persentase responden (%)", xaxis_range=[0, 100])
    tampil(fig, max(300, 34 * len(kode)), legend_bawah=True)
    N.gambar(f"Sebaran jawaban responden per butir pada modul {modul}")

    interpretasi_box(
        f"Modul <b>{modul}</b> memperoleh skor rata-rata <b>{angka(rata)}</b> dengan kategori "
        f"<b>{q.interpretasi(rata)}</b>. Indikator dengan skor tertinggi adalah "
        f"<b>{t.loc[t['Skor Rata-rata'].idxmax(), 'Indikator']}</b> ({angka(t['Skor Rata-rata'].max())}), sedangkan "
        f"indikator terendah adalah <b>{t.loc[t['Skor Rata-rata'].idxmin(), 'Indikator']}</b> "
        f"({angka(t['Skor Rata-rata'].min())}) sehingga indikator tersebut menjadi prioritas perbaikan pada modul ini. "
        f"Secara keseluruhan karakteristik dengan skor tertinggi adalah <b>{skor_kar_total.idxmax()}</b> "
        f"({angka(skor_kar_total.max())}) dan terendah <b>{skor_kar_total.idxmin()}</b> ({angka(skor_kar_total.min())}).")

# ---------------------------------------------------------------------------
# 5. Pelabelan & data
# ---------------------------------------------------------------------------
with tabs[4]:
    seksi("Pelabelan kelas berdasarkan skor komposit (M ± SD)",
          "Skor komposit S = rata-rata 31 butir setiap responden; kelas ditentukan dari rata-rata (M) dan simpangan baku (SD).")
    c1, c2 = st.columns([1.5, 1])
    with c1:
        fig = px.histogram(dr, x="skor_komposit", color="kelas", nbins=30, color_discrete_map=KELAS_WARNA,
                           category_orders={"kelas": q.CLASSES})
        for v, lab in [(batas["batas_bawah"], "M − SD"), (batas["M"], "M"), (batas["batas_atas"], "M + SD")]:
            fig.add_vline(x=v, line_dash="dash", line_color=NAVY, annotation_text=f"{lab} = {angka(v)}",
                          annotation_font_color=NAVY)
        fig.update_layout(xaxis_title="Skor komposit (S)", yaxis_title="Jumlah responden", bargap=0.06,
                          legend_title="Kelas")
        tampil(fig, 380)
        N.gambar("Distribusi skor komposit dan batas kelas")
    with c2:
        st.latex(r"M=\frac{\sum S}{n}=%s" % angka(batas["M"], 4).replace(",", "{,}"))
        st.latex(r"SD=\sqrt{\frac{\sum (S-M)^2}{n-1}}=%s" % angka(batas["SD"], 4).replace(",", "{,}"))
        N.tabel("Kriteria dan hasil pelabelan kelas")
        lab_tab = pd.DataFrame({
            "Kelas": q.CLASSES,
            "Kriteria": ["S < M − SD", "M − SD ≤ S ≤ M + SD", "S > M + SD"],
            "Batas skor": [f"S < {angka(batas['batas_bawah'])}",
                           f"{angka(batas['batas_bawah'])} ≤ S ≤ {angka(batas['batas_atas'])}",
                           f"S > {angka(batas['batas_atas'])}"],
            "Jumlah": [vc_kelas[c] for c in q.CLASSES],
            "Persentase (%)": [round(vc_kelas[c] / len(df) * 100, 1) for c in q.CLASSES]})
        st.dataframe(lab_tab, hide_index=True, width="stretch")

    seksi("Pembagian data latih–uji dan penyeimbangan SMOTE",
          f"Pembagian {int((1 - test_size) * 100)}:{int(test_size * 100)} secara stratified; SMOTE hanya diterapkan pada data latih.")
    bagi = pd.DataFrame({"Data Latih": pd.Series(res["y_train"]).value_counts(),
                         "Data Uji": pd.Series(res["y_test"]).value_counts(),
                         "Latih setelah SMOTE": res["smote_counts"]}).reindex(q.CLASSES)
    c1, c2 = st.columns([1, 1.3])
    with c1:
        N.tabel("Jumlah data latih, data uji, dan data latih setelah SMOTE")
        st.dataframe(pd.concat([bagi, bagi.sum().to_frame("Total").T]), width="stretch")
        st.caption(f"SMOTE k_neighbors = {res['k_neighbors']} · diterapkan di dalam setiap lipatan cross-validation "
                   "untuk mencegah kebocoran data.")
    with c2:
        long = bagi.reset_index(names="Kelas").melt(id_vars="Kelas", var_name="Subset", value_name="Jumlah")
        fig = px.bar(long, x="Subset", y="Jumlah", color="Kelas", barmode="group", color_discrete_map=KELAS_WARNA,
                     text="Jumlah")
        fig.update_traces(marker_cornerradius=5, textposition="outside")
        fig.update_layout(xaxis_title="", yaxis_title="Jumlah data", yaxis_range=[0, long.Jumlah.max() * 1.18])
        tampil(fig, 330, legend_bawah=True)
        N.gambar("Perbandingan jumlah data per kelas sebelum dan sesudah SMOTE")

    interpretasi_box(
        f"Skor komposit responden memiliki rata-rata M = <b>{angka(batas['M'], 4)}</b> dan simpangan baku "
        f"SD = <b>{angka(batas['SD'], 4)}</b>, sehingga batas kelas adalah {angka(batas['batas_bawah'])} dan "
        f"{angka(batas['batas_atas'])}. Hasil pelabelan menunjukkan data tidak seimbang: kelas Sedang "
        f"{vc_kelas['Sedang']} data, Rendah {vc_kelas['Rendah']} data, dan Tinggi {vc_kelas['Tinggi']} data. "
        f"Data dibagi menjadi <b>{len(res['y_train'])}</b> data latih dan <b>{len(res['y_test'])}</b> data uji. "
        f"Setelah SMOTE, setiap kelas pada data latih menjadi <b>{int(res['smote_counts'].max())}</b> data "
        f"(total {int(res['smote_counts'].sum())}), sehingga model tidak bias terhadap kelas mayoritas.")

    with st.expander("📄 Data skor per responden (lampiran)"):
        lamp = pd.DataFrame({"No. Resp.": dr.no_resp, "Skor Komposit (S)": dr.skor_komposit.round(4),
                             "S − M": (dr.skor_komposit - batas["M"]).round(4),
                             "(S − M)²": ((dr.skor_komposit - batas["M"]) ** 2).round(4), "Kelas": y,
                             "Set": np.where(dr.index.isin(res["X_test"].index), "Uji", "Latih")})
        lamp = lamp.join(q.skor_karakteristik(dr).round(2))
        pilih = st.multiselect("Filter kelas", q.CLASSES, default=q.CLASSES)
        st.dataframe(lamp[lamp.Kelas.isin(pilih)], hide_index=True, width="stretch", height=360)

# ---------------------------------------------------------------------------
# 6. Model & evaluasi
# ---------------------------------------------------------------------------
with tabs[5]:
    seksi("Hyperparameter terbaik", "Hasil grid search 18 kombinasi dengan stratified 5-fold cross-validation (metrik F1 makro).")
    c = st.columns(4)
    kpi(c[0], "n_estimators", bp["n_estimators"], "jumlah pohon keputusan", NAVY)
    kpi(c[1], "max_depth", str(bp["max_depth"]), "kedalaman maksimum pohon", BLUE)
    kpi(c[2], "min_samples_split", bp["min_samples_split"], "sampel minimum untuk split", TEAL)
    kpi(c[3], "F1 makro CV terbaik", angka(res["grid"].best_score_, 4), "rata-rata 5 lipatan", ORANGE)

    seksi("Evaluasi model pada data uji")
    c1, c2 = st.columns([1, 1.25])
    with c1:
        fig = px.imshow(cm.values, x=[f"Prediksi {c}" for c in q.CLASSES], y=[f"Aktual {c}" for c in q.CLASSES],
                        text_auto=True, color_continuous_scale=["#f3f8fd", SKY, BLUE, NAVY])
        fig.update_traces(textfont=dict(size=20))
        fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="")
        tampil(fig, 380)
        N.gambar("Confusion matrix model Random Forest pada data uji")
    with c2:
        r = rep.loc[q.CLASSES + ["macro avg"], ["precision", "recall", "f1-score", "support"]]
        long = (r.drop(columns="support").rename(index={"macro avg": "Rata-rata makro"})
                .rename(columns={"precision": "Precision", "recall": "Recall", "f1-score": "F1-score"})
                .reset_index(names="Kelas").melt(id_vars="Kelas", var_name="Metrik", value_name="Nilai"))
        fig = px.bar(long, x="Kelas", y="Nilai", color="Metrik", barmode="group",
                     color_discrete_sequence=[BLUE, ORANGE, TEAL], text=long.Nilai.map(angka))
        fig.update_traces(marker_cornerradius=4, textposition="outside")
        fig.update_layout(yaxis_range=[0, 1.15], xaxis_title="", yaxis_title="Nilai")
        tampil(fig, 380, legend_bawah=True)
        N.gambar("Precision, recall, dan F1-score setiap kelas")

    c1, c2 = st.columns(2)
    with c1:
        N.tabel("Ringkasan kinerja model pada data uji")
        st.dataframe(pd.Series(ringkas).to_frame("Nilai").assign(**{"Persentase": lambda d: d.Nilai.map(persen)})
                     .style.format({"Nilai": "{:.4f}"}), width="stretch")
        N.tabel("Kinerja model per kelas pada data uji")
        st.dataframe(r.rename(index={"macro avg": "Rata-rata makro"})
                     .style.format({"precision": "{:.4f}", "recall": "{:.4f}", "f1-score": "{:.4f}", "support": "{:.0f}"}),
                     width="stretch")
    with c2:
        N.tabel("Kinerja cross-validation pada data latih (mean ± SD)")
        cvs = res["cv_summary"].copy()
        cvs.index = ["Accuracy", "Precision (makro)", "Recall (makro)", "F1-score (makro)"]
        cvs["Mean ± SD"] = cvs.apply(lambda r: f"{angka(r['mean'], 4)} ± {angka(r['sd'], 4)}", axis=1)
        st.dataframe(cvs[["Mean ± SD"]], width="stretch")
        g = pd.DataFrame(res["grid"].cv_results_)[["param_rf__n_estimators", "param_rf__max_depth",
                                                   "param_rf__min_samples_split", "mean_test_score",
                                                   "std_test_score", "rank_test_score"]]
        g.columns = ["n_estimators", "max_depth", "min_samples_split", "F1 mean", "F1 SD", "Peringkat"]
        g["max_depth"] = g["max_depth"].astype(str)
        N.tabel("Hasil grid search hyperparameter")
        st.dataframe(g.sort_values("Peringkat").round(4), hide_index=True, width="stretch", height=250)

    if len(salah):
        N.tabel("Data uji yang salah diklasifikasikan")
        st.dataframe(pd.DataFrame({"No. Resp.": dr.loc[salah, "no_resp"],
                                   "Skor komposit": dr.loc[salah, "skor_komposit"].round(4),
                                   "Aktual": y_test_s.loc[salah],
                                   "Prediksi": res["y_pred"][np.isin(res["X_test"].index, salah)]}),
                     hide_index=True)

    benar = int(np.trace(cm.values))
    per_kelas_txt = "; ".join(f"kelas {c} precision {angka(rep.loc[c, 'precision'])}, recall "
                              f"{angka(rep.loc[c, 'recall'])}, F1-score {angka(rep.loc[c, 'f1-score'])}"
                              for c in q.CLASSES)
    salah_txt = (f" Kesalahan klasifikasi terjadi pada {len(salah)} data, yaitu responden nomor "
                 f"{', '.join(map(str, dr.loc[salah, 'no_resp'].tolist()))}."
                 if len(salah) else " Tidak ada data uji yang salah diklasifikasikan.")
    interpretasi_box(
        f"Model Random Forest terbaik menggunakan n_estimators = <b>{bp['n_estimators']}</b>, max_depth = "
        f"<b>{bp['max_depth']}</b>, dan min_samples_split = <b>{bp['min_samples_split']}</b>. Pada cross-validation "
        f"data latih diperoleh F1-score makro <b>{angka(res['cv_summary'].loc['f1', 'mean'], 4)} ± "
        f"{angka(res['cv_summary'].loc['f1', 'sd'], 4)}</b>. Pengujian pada <b>{len(res['y_test'])}</b> data uji "
        f"menghasilkan <b>{benar}</b> prediksi benar dengan accuracy <b>{persen(ringkas['Accuracy'])}</b>, precision "
        f"makro <b>{persen(ringkas['Precision (makro)'])}</b>, recall makro <b>{persen(ringkas['Recall (makro)'])}</b>, "
        f"dan F1-score makro <b>{persen(ringkas['F1-score (makro)'])}</b>. Rincian per kelas: {per_kelas_txt}."
        f"{salah_txt}")

# ---------------------------------------------------------------------------
# 7. Feature importance
# ---------------------------------------------------------------------------
with tabs[6]:
    seksi("Kepentingan karakteristik Quality in Use",
          "Rata-rata kepentingan butir pada setiap karakteristik (Gini importance dan permutation importance).")
    pc = per_char.reset_index(names="Karakteristik").melt(id_vars="Karakteristik", var_name="Metode", value_name="Kepentingan")
    pc["Metode"] = pc.Metode.map({"Gini": "Gini importance", "Permutation": "Permutation importance"})
    fig = px.bar(pc, x="Kepentingan", y="Karakteristik", color="Metode", barmode="group", orientation="h",
                 color_discrete_sequence=[BLUE, ORANGE], text=pc.Kepentingan.map(lambda v: angka(v, 4)))
    fig.update_traces(marker_cornerradius=5, textposition="outside")
    fig.update_layout(yaxis_title="", xaxis_title="Nilai kepentingan", yaxis_categoryorder="array",
                      yaxis_categoryarray=per_char.sort_values("Gini").index.tolist(),
                      xaxis_range=[0, pc.Kepentingan.max() * 1.25])
    tampil(fig, 390, legend_bawah=True)
    N.gambar("Tingkat kepentingan setiap karakteristik Quality in Use")
    pcr = per_char.copy()
    pcr["Peringkat Gini"] = pcr.Gini.rank(ascending=False).astype(int)
    pcr["Peringkat Permutation"] = pcr.Permutation.rank(ascending=False).astype(int)
    N.tabel("Kepentingan dan peringkat karakteristik Quality in Use")
    st.dataframe(pcr.sort_values("Peringkat Gini").style.format({"Gini": "{:.4f}", "Permutation": "{:.4f}"}),
                 width="stretch")

    seksi("Kepentingan per butir pernyataan")
    metode = st.radio("Urutkan butir berdasarkan", ["Gini", "Permutation"], horizontal=True)
    top = imp.sort_values(metode, ascending=False).head(15).iloc[::-1].reset_index(names="Butir")
    top["Label"] = top.Butir + " · " + top.indikator + " (" + top.modul + ")"
    fig = px.bar(top, x=metode, y="Label", orientation="h", color="karakteristik",
                 color_discrete_map=dict(zip(q.CHARACTERISTICS, KAR_WARNA)),
                 error_x="Permutation SD" if metode == "Permutation" else None,
                 hover_data=["indikator"], labels={"karakteristik": "Karakteristik"})
    fig.update_traces(marker_cornerradius=4)
    fig.update_layout(yaxis_title="", xaxis_title=f"{metode} importance", yaxis_categoryorder="array",
                      yaxis_categoryarray=top.Label.tolist())
    tampil(fig, 540, legend_bawah=True)
    N.gambar(f"Lima belas butir dengan {metode} importance tertinggi")
    with st.expander("📄 Tabel kepentingan seluruh butir"):
        N.tabel("Gini dan permutation importance setiap butir")
        st.dataframe(imp.sort_values("Gini", ascending=False).round(4), width="stretch", height=320)

    top3 = imp.sort_values("Gini", ascending=False).head(3)
    top3_txt = ", ".join(f"<b>{k}</b> ({r.indikator}, modul {r.modul}; {angka(r.Gini, 4)})" for k, r in top3.iterrows())
    urut = " > ".join(per_char.sort_values("Gini", ascending=False).index)
    interpretasi_box(
        f"Berdasarkan Gini importance, urutan kepentingan karakteristik adalah {urut}. Karakteristik "
        f"<b>{kar_top_gini}</b> memiliki kepentingan rata-rata tertinggi ({angka(per_char.Gini.max(), 4)})"
        f"{', dan hasil ini konsisten dengan permutation importance' if kar_top_gini == kar_top_perm else f', sedangkan permutation importance menempatkan <b>{kar_top_perm}</b> di urutan pertama'}. "
        f"Tiga butir paling berpengaruh adalah {top3_txt}. Artinya, karakteristik {kar_top_gini} menjadi faktor "
        f"yang paling menentukan kelas kualitas penggunaan SIA menurut model.")

# ---------------------------------------------------------------------------
# 8. Kesimpulan & unduh
# ---------------------------------------------------------------------------
with tabs[7]:
    seksi("Kesimpulan hasil penelitian", "Ringkasan temuan yang dapat dijadikan dasar Bab IV (Pembahasan) dan Bab V (Kesimpulan).")
    recall_kelas = rep.loc[q.CLASSES, "recall"]
    catatan_kelas = ("" if recall_kelas.min() >= 0.7 else
                     f", meskipun recall pada kelas {recall_kelas.idxmin()} masih rendah "
                     f"({angka(recall_kelas.min())}) karena jumlah datanya paling sedikit")
    poin = [
        f"Instrumen penelitian yang terdiri atas {len(val)} butir pernyataan dinyatakan <b>valid</b> "
        f"({(val.Keterangan == 'Valid').sum()} butir valid) dan <b>reliabel</b> pada kelima karakteristik "
        f"Quality in Use (Cronbach's Alpha {angka(rel[rel.columns[2]].min(), 3)}–{angka(rel[rel.columns[2]].max(), 3)}).",
        f"Kualitas penggunaan Sistem Informasi Akademik menurut {len(df)} responden berada pada kategori "
        f"<b>{q.interpretasi(batas['M'])}</b> dengan skor rata-rata {angka(batas['M'])}. Modul "
        f"{mod.loc[mod['Skor Rata-rata'].idxmax(), 'Modul']} memperoleh skor tertinggi "
        f"({angka(mod['Skor Rata-rata'].max())}) dan modul {mod.loc[mod['Skor Rata-rata'].idxmin(), 'Modul']} terendah "
        f"({angka(mod['Skor Rata-rata'].min())}).",
        f"Berdasarkan pelabelan M ± SD, responden terbagi menjadi kelas Rendah ({vc_kelas['Rendah']}), Sedang "
        f"({vc_kelas['Sedang']}), dan Tinggi ({vc_kelas['Tinggi']}). Ketidakseimbangan kelas ditangani dengan SMOTE "
        f"pada data latih.",
        f"Algoritma <b>Random Forest</b> (n_estimators = {bp['n_estimators']}, max_depth = {bp['max_depth']}, "
        f"min_samples_split = {bp['min_samples_split']}) menghasilkan accuracy <b>{persen(ringkas['Accuracy'])}</b>, "
        f"precision {persen(ringkas['Precision (makro)'])}, recall {persen(ringkas['Recall (makro)'])}, dan "
        f"F1-score makro <b>{persen(ringkas['F1-score (makro)'])}</b> pada data uji, sehingga model "
        f"{'sangat baik' if ringkas['F1-score (makro)'] >= 0.9 else ('baik' if ringkas['F1-score (makro)'] >= 0.8 else 'cukup baik')} "
        f"dalam mengklasifikasikan kualitas penggunaan SIA"
        f"{catatan_kelas}.",
        f"Karakteristik yang paling berpengaruh terhadap klasifikasi adalah <b>{kar_top_gini}</b> (Gini importance)"
        f"{'' if kar_top_gini == kar_top_perm else f' dan <b>{kar_top_perm}</b> (permutation importance)'}. "
        f"Indikator dengan skor terendah dapat dijadikan prioritas pengembangan SIA.",
    ]
    for i, p in enumerate(poin, 1):
        st.markdown(f"<div class='concl'><span class='no'>{i}</span>{p}</div>", unsafe_allow_html=True)

    seksi("Unduh seluruh tabel hasil", "Semua tabel dalam satu file Excel (satu sheet per tabel) untuk dimasukkan ke naskah skripsi.")
    lamp_all = pd.DataFrame({"No. Resp.": dr.no_resp, "Skor Komposit (S)": dr.skor_komposit.round(4), "Kelas": y,
                             "Set": np.where(dr.index.isin(res["X_test"].index), "Uji", "Latih")}).join(
        q.skor_karakteristik(dr).round(2))
    desk_all = pd.concat([q.deskriptif_modul(dr, m).assign(Modul=m) for m in q.MODULES], ignore_index=True)
    cvs_x = res["cv_summary"].copy()
    cvs_x.index = ["Accuracy", "Precision (makro)", "Recall (makro)", "F1-score (makro)"]
    sheets = {
        "1 Responden PT": kampus, "2 Demografi": frek, "3 Validitas": val, "4 Reliabilitas": rel,
        "5 Skor Modul": mod, "6 Deskriptif Indikator": desk_all, "7 Heatmap Kar x Modul": heat.round(2),
        "8 Pelabelan": lab_tab, "9 Pembagian Data": bagi, "10 Confusion Matrix": cm,
        "11 Metrik Uji": pd.Series(ringkas).to_frame("Nilai"), "12 Metrik per Kelas": r,
        "13 Cross Validation": cvs_x, "14 Grid Search": g.sort_values("Peringkat"),
        "15 Importance Karakteristik": pcr, "16 Importance Butir": imp.sort_values("Gini", ascending=False),
        "17 Data Responden": lamp_all,
    }
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for nama, d in sheets.items():
            d.to_excel(w, sheet_name=nama[:31], index=not isinstance(d.index, pd.RangeIndex))
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Unduh semua tabel (Excel)", buf.getvalue(), "hasil_penelitian_qiu_sia.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary", width="stretch")
    c2.download_button("⬇️ Unduh data skor per responden (CSV)", lamp_all.to_csv(index=False).encode("utf-8"),
                       "data_skor_responden.csv", "text/csv", width="stretch")
    st.caption("Grafik dapat diunduh satu per satu sebagai PNG resolusi tinggi melalui ikon kamera 📷 di pojok kanan atas setiap grafik.")

# ---------------------------------------------------------------------------
# 9. Simulasi prediksi
# ---------------------------------------------------------------------------
with tabs[8]:
    seksi("Simulasi prediksi kelas kualitas penggunaan",
          "Isi jawaban asli 1–5 (1 = Sangat Tidak Setuju … 5 = Sangat Setuju). Butir negatif (R1–R5) dibalik otomatis.")
    jawab = {}
    with st.form("form_prediksi"):
        cols = st.columns(4)
        for i, m in enumerate(q.MODULES):
            with cols[i]:
                st.markdown(f"**{m}**")
                for rr in q.ITEM_META[q.ITEM_META.modul == m].itertuples():
                    default = 2 if rr.jenis == "Negatif" else 4
                    jawab[rr.kode] = st.select_slider(f"{rr.kode} · {rr.indikator}" + (" (negatif)" if rr.jenis == "Negatif" else ""),
                                                      options=[1, 2, 3, 4, 5], value=default, key=f"in_{rr.kode}")
        kirim = st.form_submit_button("🔮 Prediksi", type="primary", width="stretch")
    if kirim:
        x = pd.DataFrame([{k: (6 - v if k in q.NEGATIVE else v) for k, v in jawab.items()}])[q.FEATURES]
        pred = res["model"].predict(x)[0]
        proba = pd.Series(res["model"].predict_proba(x)[0], index=res["model"].classes_).reindex(q.CLASSES)
        skor = x.mean(axis=1).iloc[0]
        aturan = "Rendah" if skor < batas["batas_bawah"] else ("Tinggi" if skor > batas["batas_atas"] else "Sedang")
        c = st.columns(3)
        kpi(c[0], "Prediksi Random Forest", pred, f"probabilitas {persen(proba[pred], 1)}", KELAS_WARNA[pred])
        kpi(c[1], "Skor komposit", angka(skor, 4), q.interpretasi(skor), BLUE)
        kpi(c[2], "Kelas menurut batas M ± SD", aturan, "pembanding aturan pelabelan", KELAS_WARNA[aturan])
        fig = px.bar(x=proba.index, y=proba.values, color=proba.index, color_discrete_map=KELAS_WARNA,
                     text=[persen(v, 1) for v in proba.values])
        fig.update_traces(marker_cornerradius=5, textposition="outside")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Probabilitas", yaxis_range=[0, 1.12])
        tampil(fig, 300)
        st.dataframe(q.skor_karakteristik(x).round(2), hide_index=True)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(f"""
<div style='margin-top:36px;padding:16px 0;border-top:1px solid #dfe5ee;text-align:center;color:#6b7a8c;font-size:.85rem'>
Dashboard hasil penelitian skripsi · Quality in Use ISO/IEC 25010:2011 Sistem Informasi Akademik ·
Random Forest + SMOTE · Data kuesioner {len(df)} responden (identitas responden telah dianonimkan)
</div>""", unsafe_allow_html=True)
