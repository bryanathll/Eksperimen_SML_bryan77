# Eksperimen SML — Telco Customer Churn (bryan77)

Kriteria 1 submission untuk kelas **Membangun Sistem Machine Learning (Dicoding)**.
Repository ini berisi eksperimen, otomatisasi preprocessing, dan workflow CI untuk
dataset **Telco Customer Churn**.

## Struktur Repository

```
Eksperimen_SML_bryan77
├── .github/workflows/preprocess.yml      # GitHub Actions: auto-preprocessing (Advanced)
├── telco_raw/
│   └── Telco-Customer-Churn.csv          # dataset mentah (7.043 baris, 21 kolom)
├── preprocessing/
│   ├── Eksperimen_bryan77.ipynb          # eksperimen manual: loading, EDA, preprocessing
│   ├── automate_bryan77.py               # otomatisasi preprocessing (fungsi reusable)
│   └── telco_preprocessing/
│       └── telco_churn_preprocessed.csv  # dataset hasil preprocessing (siap latih)
├── requirements.txt
└── README.md
```

## Dataset

- **Sumber:** IBM Telco Customer Churn (7.043 pelanggan, 21 kolom).
- **Target:** `Churn` (`Yes`/`No`) — churn rate ~26,5%.
- **Karakteristik:** `customerID` (identifier), `TotalCharges` (tersimpan sebagai
  teks dengan nilai kosong), dan banyak fitur kategorikal.

## Langkah Preprocessing

Urutan langkah di `Eksperimen_bryan77.ipynb` dan `automate_bryan77.py` **identik**:

1. Hapus kolom identifier `customerID`.
2. Perbaiki `TotalCharges` → numerik, imputasi nilai hilang dengan **median**.
3. Encode target `Churn` & kolom biner (`gender`, `Partner`, `Dependents`,
   `PhoneService`, `PaperlessBilling`) ke 0/1.
4. **One-hot encoding** kolom kategorikal multi-kelas (`drop_first=True`).
5. Stratified train/test split (`test_size=0.2`, `random_state=42`).

> Catatan: *feature scaling* sengaja **tidak** disimpan di CSV. Scaling diterapkan
> di dalam `Pipeline` model (Kriteria 2) agar di-*fit* hanya pada data latih
> (mencegah kebocoran data) dan ikut tersimpan saat model di-*serve* (Kriteria 4).

Hasil akhir: dataset numerik **7.043 × 31** (30 fitur + target) siap dilatih.

## Cara Menjalankan (lokal)

```bash
pip install -r requirements.txt

# Otomatisasi preprocessing (menghasilkan CSV siap latih)
cd preprocessing
python automate_bryan77.py \
  --input ../telco_raw/Telco-Customer-Churn.csv \
  --output telco_preprocessing/telco_churn_preprocessed.csv
```

Atau impor fungsinya:

```python
from automate_bryan77 import preprocess_data
X_train, X_test, y_train, y_test = preprocess_data(
    "../telco_raw/Telco-Customer-Churn.csv"
)
```

## GitHub Actions (Advanced)

Workflow [`.github/workflows/preprocess.yml`](.github/workflows/preprocess.yml)
berjalan otomatis ketika data mentah / skrip preprocessing berubah, atau dipicu
manual (`workflow_dispatch`). Workflow akan:

1. Menyiapkan Python 3.12.7 + dependencies.
2. Menjalankan `automate_bryan77.py` untuk menghasilkan dataset terbaru.
3. Mengunggah dataset sebagai **artifact** dan meng-*commit* kembali versi
   terbaru ke repository.

## Environment

- Python 3.12.7
- pandas 2.2.3, numpy 1.26.4, scikit-learn 1.5.2, matplotlib 3.10.9, seaborn 0.13.2
