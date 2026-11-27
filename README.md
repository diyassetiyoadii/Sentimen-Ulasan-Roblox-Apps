# 🎮 Roblox Sentiment Analysis App
# Kunjungi Website : https://taklasifikasidiyas-dpkafelslp84xdji6jhyfy.streamlit.app/

> **Tugas Akhir** — Komparasi Algoritma Regresi Logistik, SVM, dan Random Forest  
> dalam Klasifikasi Sentimen Ulasan Aplikasi Roblox Berbasis SMOTE dan PSO

---

## 📁 Struktur Proyek

```
roblox_sentiment_app/
│
├── app.py                  ← Aplikasi Streamlit utama
├── requirements.txt        ← Daftar library Python
├── database.sql            ← Script SQL untuk buat tabel
├── README.md               ← Dokumentasi ini
│
├── roblox_train_data.csv   ← Dataset training (letakkan di sini)
├── roblox_test_data.csv    ← Dataset testing (letakkan di sini)
│
├── models/
│   ├── best_model.pkl      ← Model terbaik (dibuat otomatis saat training)
│   └── tfidf_vectorizer.pkl← TF-IDF vectorizer (dibuat otomatis saat training)
│
└── utils/
    ├── __init__.py
    ├── database.py         ← Koneksi dan operasi MySQL
    ├── preprocessing.py    ← Pipeline preprocessing teks
    ├── modelling.py        ← Training & prediksi model ML
    └── evaluation.py       ← Visualisasi metrik (Plotly)
```

---

## ⚙️ Cara Penerapan di XAMPP (Database)

### Langkah 1 — Install XAMPP
Download dan install XAMPP dari [https://www.apachefriends.org](https://www.apachefriends.org)

### Langkah 2 — Jalankan XAMPP
1. Buka **XAMPP Control Panel**
2. Klik **Start** pada **Apache**
3. Klik **Start** pada **MySQL**
4. Pastikan keduanya berstatus **Running** (hijau)

### Langkah 3 — Buat Database via phpMyAdmin
1. Buka browser, akses: `http://localhost/phpmyadmin`
2. Klik **New** di panel kiri
3. Isi nama database: `roblox_sentiment_db`
4. Pilih collation: `utf8mb4_unicode_ci`
5. Klik **Create**

### Langkah 4 — Import Tabel
**Cara A — Import file SQL:**
1. Pilih database `roblox_sentiment_db`
2. Klik tab **Import**
3. Pilih file `database.sql` dari folder proyek
4. Klik **Go**

**Cara B — Jalankan via SQL Editor:**
1. Klik tab **SQL**
2. Copy-paste seluruh isi `database.sql`
3. Klik **Go**

### Langkah 5 — Verifikasi
Pastikan 3 tabel berhasil dibuat:
- `ulasan_roblox`
- `hasil_evaluasi`
- `riwayat_prediksi`

---

## 💻 Cara Menjalankan di VS Code

### Langkah 1 — Persiapan
```bash
# Pastikan Python 3.9+ terinstall
python --version

# Buka folder proyek di VS Code
```

### Langkah 2 — Buat Virtual Environment
```bash
# Windows
python -m venv venv

# Mac/Linux
python3 -m venv venv
```

### Langkah 3 — Aktifkan Virtual Environment
```bash
# Windows (Command Prompt)
venv\Scripts\activate

# Windows (PowerShell)
venv\Scripts\Activate.ps1

# Mac/Linux
source venv/bin/activate
```

Tanda berhasil: nama environment muncul di terminal `(venv) C:\...`

### Langkah 4 — Install Library
```bash
pip install -r requirements.txt
```

> ⏳ Proses ini membutuhkan waktu 3-10 menit tergantung koneksi internet.

### Langkah 5 — Siapkan Dataset
Letakkan file CSV di folder yang sama dengan `app.py`:
- `roblox_train_data.csv` — kolom: `steming_data`, `Label`
- `roblox_test_data.csv` — kolom: `steming_data`, `Label`

### Langkah 6 — Jalankan Aplikasi
```bash
streamlit run app.py
```

### Langkah 7 — Buka Browser
Aplikasi otomatis terbuka di:
```
http://localhost:8501
```

---

## 🚀 Cara Menggunakan Aplikasi

### A. Training Model (Pertama Kali)
1. Klik panel **⚙️ Training Model**
2. Pastikan path dataset sudah benar
3. Klik **🚀 Mulai Training Model**
4. Tunggu proses selesai (~5-30 menit tergantung spesifikasi komputer)
5. Model terbaik otomatis tersimpan di `models/best_model.pkl`

### B. Prediksi Sentimen
1. Paste komentar/ulasan Roblox di text area
2. Klik **🔮 Prediksi Sentimen**
3. Lihat hasil:
   - 😊 **POSITIF** — warna hijau
   - 😐 **NETRAL** — warna kuning
   - 😠 **NEGATIF** — warna merah
4. Probabilitas ditampilkan dalam bar chart interaktif
5. Hasil preprocessing ditampilkan step-by-step

---

## 🔬 Pipeline Machine Learning

```
Raw Text
   │
   ▼
[1] Cleaning       → Hapus URL, emoji, simbol, angka
   │
   ▼
[2] Case Folding   → Huruf kecil semua
   │
   ▼
[3] Normalisasi    → Slang → kata baku (gak→tidak, bgt→banget)
   │
   ▼
[4] Stopword       → Hapus kata umum (dan, yang, di, ke...)
   │
   ▼
[5] Stemming       → Kata dasar (Sastrawi / fallback)
   │
   ▼
[6] TF-IDF         → Vektor fitur (max 3000, n-gram 1-3)
   │
   ▼
[7] SMOTE          → Oversampling kelas minoritas
   │
   ▼
[8] PSO            → Seleksi fitur optimal (10 partikel, 5 iter)
   │
   ▼
[9] Training       → LR / SVM / Random Forest
   │
   ▼
[10] Evaluasi      → Pilih model F1 tertinggi
```

---

## 📊 Label Sentimen

| Rating (Score) | Label     |
|----------------|-----------|
| 4 atau 5       | Positif   |
| 3              | Netral    |
| 1 atau 2       | Negatif   |

---

## 🗄️ Konfigurasi Database

File `utils/database.py` — ubah sesuai konfigurasi XAMPP Anda:

```python
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',       # kosong untuk XAMPP default
    'database': 'roblox_sentiment_db',
    'port': 3306
}
```

---

## 📦 Library Utama

| Library              | Fungsi                          |
|---------------------|---------------------------------|
| `streamlit`         | Framework web app               |
| `scikit-learn`      | Model ML & evaluasi             |
| `imbalanced-learn`  | SMOTE oversampling              |
| `pyswarms`          | PSO feature selection           |
| `Sastrawi`          | Stemming Bahasa Indonesia       |
| `plotly`            | Visualisasi interaktif          |
| `mysql-connector`   | Koneksi database MySQL          |
| `joblib`            | Simpan/load model               |

---

## ❓ Troubleshooting

**Database tidak terhubung:**
- Pastikan XAMPP → MySQL sudah **Start**
- Cek konfigurasi `DB_CONFIG` di `utils/database.py`
- Pastikan database `roblox_sentiment_db` sudah dibuat

**Model tidak ditemukan:**
- Jalankan training terlebih dahulu via panel **⚙️ Training Model**

**Sastrawi tidak terinstall:**
- Aplikasi tetap berjalan dengan fallback stemming sederhana
- Install manual: `pip install Sastrawi`

**pyswarms error:**
- Install: `pip install pyswarms`
- Jika gagal, PSO fallback menggunakan semua fitur TF-IDF

---

*Dibuat untuk Tugas Akhir — Program Studi Informatika*
