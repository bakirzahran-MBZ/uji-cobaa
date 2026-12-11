"""Latih model sekali di laptop (pengaturan default dashboard) dan simpan ke hasil_model.joblib.
Jalankan ulang skrip ini jika data_kuesioner.xlsx berubah:  python buat_hasil_model.py
"""
from pathlib import Path

import joblib

import qiu_core as q

here = Path(__file__).parent
df = q.filter_data(q.load_raw(here / "data_kuesioner.xlsx"), None, False)
dr = q.recode(df)
S, y, batas = q.label_kelas(dr)
X = dr[q.FEATURES]
res = q.train_model(X, y, test_size=0.2, random_state=42)
imp, per_char = q.feature_importance(res["model"], res["X_test"], res["y_test"])
joblib.dump((res, imp, per_char), here / "hasil_model.joblib", compress=3)
_, _, ringkas = q.evaluasi(res["y_test"], res["y_pred"])
print(len(df), "responden |", {k: round(v, 4) for k, v in ringkas.items()})
