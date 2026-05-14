# Fuzzy Expert System — Smart Grid Stability

Aplikasi Streamlit untuk klasifikasi stabilitas jaringan listrik
**Decentral Smart Grid Control (DSGC)** berbasis sistem pakar fuzzy
**Mamdani** dengan defuzzifikasi **centroid (COG)**.

## Tentang Proyek

- **Mata kuliah:** Sistem Cerdas / Knowledge-Based Intelligent Systems
- **Dataset:** UCI Electrical Grid Stability Simulated Dataset
- **Input:** 12 fitur (τ₁–₄, p₁–₄, g₁–₄) → diagregasi menjadi 3 fitur
- **Rule base:** 16 aturan IF-THEN
- **Output:** stability index ∈ [0, 1] + zona peringatan 3-tingkat

## Struktur File

```
streamlit_app/
├── app.py                  # Aplikasi Streamlit utama
├── fuzzy_es_config.json    # Konfigurasi MF + rule base (dari notebook)
├── requirements.txt        # Daftar dependensi Python
└── README.md
```

## Jalankan Lokal

```bash
# 1. Buat virtual environment
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
.venv\Scripts\activate             # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Jalankan aplikasi
streamlit run app.py
```

Buka `http://localhost:8501` di browser.

## Deploy ke Streamlit Cloud

1. Push folder ini ke repository GitHub publik
2. Buka <https://share.streamlit.io>, sign in dengan GitHub
3. New app → pilih repo → set **Main file path** = `app.py`
4. Klik **Deploy**
