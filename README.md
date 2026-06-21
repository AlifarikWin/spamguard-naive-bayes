# SpamGuard — Deteksi SMS Spam Menggunakan Naive Bayes

Aplikasi web untuk mendeteksi SMS spam secara otomatis menggunakan algoritma
**Multinomial Naive Bayes**, dibangun dengan Python + Streamlit.

## Struktur Folder

```
sms_spam_project/
├── app.py                  # Aplikasi Streamlit utama
├── train_model.py          # Script training & evaluasi model
├── requirements.txt        # Daftar library yang dibutuhkan
├── sample_test.csv         # Contoh data untuk fitur "Coba dengan Data Contoh"
├── .streamlit/
│   └── config.toml         # Tema dark mode custom
├── data/
│   ├── spam_raw.csv        # Dataset asli (SMS Spam Collection)
│   └── spam_clean.csv      # Dataset setelah dibersihkan
└── model/
    ├── nb_model.pkl         # Model Naive Bayes terlatih
    ├── vectorizer.pkl        # CountVectorizer terlatih
    └── metrics.json          # Hasil evaluasi (akurasi, confusion matrix, dll)
```

## Cara Menjalankan di Komputer Sendiri

### 1. Pastikan Python sudah terinstall
Cek dengan mengetik di terminal/command prompt:
```bash
python --version
```
Kalau belum ada, download dulu di [python.org](https://www.python.org/downloads/) (pilih versi 3.10 ke atas).

### 2. Install library yang dibutuhkan
Buka terminal, masuk ke folder project ini, lalu jalankan:
```bash
pip install -r requirements.txt
```

### 3. (Opsional) Latih ulang model
Model sudah tersedia di folder `model/`, jadi langkah ini bisa dilewati.
Tapi kalau mau melatih ulang dari awal:
```bash
python train_model.py
```

### 4. Jalankan aplikasinya
```bash
streamlit run app.py
```

Setelah itu, browser akan otomatis terbuka ke alamat seperti:
```
http://localhost:8501
```

Kalau browser tidak terbuka otomatis, copy-paste alamat tersebut secara manual.

## Cara Berhenti
Kembali ke terminal, tekan `Ctrl + C`.

## Fitur Aplikasi
1. **Ringkasan Model** — statistik akurasi, confusion matrix, kata-kata paling berpengaruh
2. **Cek Pesan Manual** — ketik/tempel pesan SMS, langsung dapat hasil Spam/Ham
3. **Analisis Massal (CSV)** — upload file CSV berisi banyak pesan sekaligus, lihat distribusinya

## Dataset
Menggunakan *SMS Spam Collection Dataset* (5.169 pesan setelah dibersihkan,
berasal dari UCI Machine Learning Repository / Kaggle).

## Hasil Evaluasi Model
| Metrik | Nilai |
|---|---|
| Akurasi | 98.26% |
| Precision (Spam) | 94.49% |
| Recall (Spam) | 91.60% |
| F1-Score | 93.02% |
