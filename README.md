<div align="center">

# 🍈 AgriMelon

### Robot Pemanen Kebun Melon Cerdas
*A\* · BFS · Logika Fuzzy · Genetic Algorithm dalam satu sistem agen terpadu*

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Visualisasi-Matplotlib-11557c)
![Tests](https://img.shields.io/badge/Tests-6%20lulus-brightgreen)

**Tugas Besar Praktikum Kecerdasan Buatan**
Program Studi Teknik Komputer, Fakultas Teknik Elektro, Telkom University Surabaya, 2026

</div>

---

## 📖 Deskripsi

AgriMelon adalah simulasi robot pemanen yang bergerak di kebun melon berbentuk grid 20 × 20. Robot harus memanen 10 melon dengan tingkat kematangan berbeda, melewati medan tanah, lumpur, dan parit, lalu kembali ke gudang. Robot memutuskan tiga hal:

1. **Seberapa mendesak** tiap melon dipanen (Logika Fuzzy).
2. **Urutan** melon yang dikunjungi (Genetic Algorithm).
3. **Jalur termurah** antar titik (A\*, dengan BFS sebagai pembanding).

## 🧩 Modul

| Modul | File | Peran |
|---|---|---|
| **A\*** | `src/search.py` | Pencari jalur utama, heuristik Manhattan × biaya terkecil (admissible) |
| **BFS** | `src/search.py` | Pembanding: meminimalkan langkah, mengabaikan biaya |
| **Logika Fuzzy** | `src/fuzzy.py` | Mamdani, 2 masukan (kematangan, jarak), 1 keluaran (prioritas), 9 aturan, centroid |
| **Genetic Algorithm** | `src/ga.py` | Urutan panen: kromosom permutasi, seleksi turnamen, OX crossover, mutasi swap, elitism |

Semua algoritma ditulis sendiri. NetworkX hanya dipakai di `tests/` untuk memeriksa kebenaran hasil.

## 🔄 Alur Sistem

```
config.json ─► Peta + melon
                   │
   A*: jarak gudang→melon ─► Fuzzy: prioritas tiap melon
                   │                       │
                   ▼                       ▼
   Matriks jarak semua titik ─────► GA: urutan panen terbaik
                                           │
                                           ▼
                  Jalur antar titik (A*/BFS) ─► Visualisasi / animasi
```

## 🗂️ Struktur Proyek

```
agrimelon/
├── main.py              # Program utama (menu, simulasi, eksperimen)
├── config.json          # Peta, melon, himpunan & aturan fuzzy, parameter GA
├── requirements.txt
├── src/
│   ├── environment.py   # Model grid berbobot dan pemuat konfigurasi
│   ├── search.py        # A* dan BFS
│   ├── fuzzy.py         # Fungsi keanggotaan dan inferensi Mamdani
│   ├── ga.py            # Operator GA, fitness, brute force
│   ├── pipeline.py      # Fuzzy → matriks jarak → GA → rute
│   ├── visualizer.py    # Matplotlib: peta, animasi, grafik
│   └── experiments.py   # Eksperimen Bab III laporan
├── tests/test_core.py   # Pemeriksaan kebenaran (vs NetworkX, OX, fuzzy, GA)
└── results/             # CSV dan gambar hasil eksperimen
```

## ⚙️ Instalasi

Prasyarat: **Python 3.10+**.

```bash
cd agrimelon
python -m venv venv
# Windows:      venv\Scripts\activate
# Linux/macOS:  source venv/bin/activate
pip install -r requirements.txt
```

Pustaka: `numpy`, `matplotlib`, `networkx` (hanya verifikasi), `pytest` (opsional).

## ▶️ Cara Menjalankan

```bash
python main.py                      # menu interaktif
python main.py --search astar       # langsung jalankan dengan A*
python main.py --search bfs         # dengan BFS
python main.py --search astar --animate               # animasi robot
python main.py --no-gui --save results/rute.png       # simpan gambar tanpa jendela
python main.py --no-gui --animate --save results/animasi.gif
python main.py --experiments        # semua eksperimen laporan → results/
python main.py --config peta_lain.json --seed 7
python -m pytest tests/             # atau: python tests/test_core.py
```

### Menu interaktif

| Menu | Fungsi |
|---|---|
| 1 | Pilih algoritma pencarian (A\* atau BFS) |
| 2 | Ubah kematangan satu melon (masukan fuzzy) |
| 3 | Reset kematangan dari config |
| 4 / 5 | Jalankan simulasi statis / animasi |
| 6 | Jalankan semua eksperimen |

Mengubah kematangan lalu menjalankan ulang akan mengubah prioritas fuzzy dan urutan panen.

## 🛠️ Konfigurasi (`config.json`)

Peta, biaya medan, posisi melon, himpunan dan aturan fuzzy, serta parameter GA dapat diubah tanpa menyentuh kode.

| Simbol | Arti | Biaya |
|---|---|---|
| `.` | Jalan tanah | 1 |
| `m` | Bedengan berlumpur | 3 |
| `w` | Parit / genangan | 5 |
| `#` | Rintangan (tidak dapat dilewati) | ∞ |
| `S` | Gudang (titik awal dan akhir) | 1 |

Bagian penting:

```jsonc
{
  "grid": ["S.........w....mmmm.", "..."],                 // 20 baris × 20 kolom
  "terrain_cost": {".": 1, "m": 3, "w": 5, "S": 1},
  "melons": [{"id": 0, "pos": [2, 6], "ripeness": 85}],      // pos = [baris, kolom]
  "fuzzy": {"ripeness": {...}, "distance": {...}, "priority": {...}, "rules": {...}},
  "ga": {"population": 200, "generations": 300, "crossover_rate": 0.9,
         "mutation_rate": 0.1, "tournament_size": 3, "elitism": 2,
         "lambda": 1.0, "seed": 42}
}
```

## 🧠 Ringkasan Rancangan

**A\*:** `f(n) = g(n) + h(n)`, `h(n) = c_min × jarak Manhattan` dengan `c_min = 1`. Admissible karena setiap langkah berbiaya minimal 1 dan jumlah langkah minimal sama dengan jarak Manhattan.

**Fuzzy (Mamdani, centroid), 9 aturan:**

| Kematangan \ Jarak | Dekat | Sedang | Jauh |
|---|---|---|---|
| Belum matang | Rendah | Rendah | Rendah |
| Hampir matang | Sedang | Sedang | Rendah |
| Matang | Tinggi | Tinggi | Sedang |

**GA:** kromosom permutasi melon. Biaya `J = C + λ · Σ (pᵢ/100) · tᵢ` (C = biaya perjalanan total, tᵢ = biaya kumulatif sampai melon ke-i, pᵢ = prioritas fuzzy), fitness `= 1/(1+J)`. Semakin besar prioritas, semakin dihukum bila dipanen terlambat, sehingga masukan fuzzy mengubah urutan.

## 📊 Eksperimen

`python main.py --experiments` mencetak tabel dan menyimpan file di `results/`:

| Eksperimen | Keluaran |
|---|---|
| 1. A\* vs BFS, 5 pasangan titik, waktu rata-rata 10× | `exp1_search.csv` |
| 2. Grafik keanggotaan, 6 uji masukan fuzzy, bukti fuzzy mengubah urutan | `exp2_membership.png`, `exp2_fuzzy_cases.csv`, `exp2_fuzzy_proof.csv` |
| 3. GA, 4 kombinasi parameter × 5 seed, kurva konvergensi | `exp3_ga.csv`, `exp3_convergence.png` |
| 4. GA vs brute force pada 8 tujuan | `exp4_bruteforce.csv` |
| Tambahan: GA vs aturan sederhana | `exp5_baseline.csv` |

Contoh hasil (A\* vs BFS) dari satu kali jalan; waktu bergantung perangkat:

| Pasangan | A\* biaya | BFS biaya | A\* simpul | BFS simpul |
|---|---|---|---|---|
| S → M9 | 26 | 32 | 27 | 286 |
| M2 → M8 | 31 | 43 | 165 | 330 |
| M1 → M6 | 19 | 23 | 45 | 191 |

> Pada 8 tujuan brute force masih cepat (40.320 permutasi). Keunggulan GA terlihat saat jumlah tujuan bertambah (10 tujuan sudah 3,6 juta permutasi). Gunakan angka hasil run Anda sendiri untuk laporan.

## 🎬 Video Demo

[Isi tautan video] (judul: `101102400050_Ridho-Fathurrahman_Demo-KB`)

## 📚 Referensi

- Russell & Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed.
- Hart, Nilsson & Raphael (1968), A Formal Basis for the Heuristic Determination of Minimum Cost Paths.
- Zadeh (1965), Fuzzy Sets. Mamdani & Assilian (1975).
- Goldberg (1989), Genetic Algorithms. Davis (1985), Order Crossover.

## 🤖 Pernyataan Bantuan AI

Perancangan sistem, kode, laporan, dan README dibantu oleh Claude (Anthropic). Seluruh program dapat saya jelaskan. [Sesuaikan dengan keadaan sebenarnya.]

## 👤 Penulis

**Ridho Fathurrahman** · NIM 101102400050 · Kelas CE-07-02
Teknik Komputer, Telkom University Surabaya
