# TA-13: Simulasi Dinamika Interaksi Populasi Predator-Prey (Lotka-Volterra)

Aplikasi web interaktif berbasis **Streamlit** untuk menyimulasikan dinamika populasi mangsa (*Snowshoe Hare*, $x$) dan predator (*Canadian Lynx*, $y$) menggunakan model diferensial **Lotka-Volterra** berdasarkan catatan kulit Hudson's Bay Company (**1845–1935**) dari dataset `pelt` (`tsibbledata`).

---

## 1. Penjelasan Pembuatan Aplikasi

Aplikasi ini dibuat untuk melengkapi rangkaian **TA-13** pada modul Praktikum Pemodelan dan Simulasi dengan menghubungkan hasil analisis numerik di Jupyter Notebook ke antarmuka interaktif yang mudah diuji dan di-deploy:

1. **Penyiapan & Konversi Dataset:** Data mentah `pelt.rda` (dari paket `tsibbledata`) dibaca menggunakan `pyreadr` di notebook dan dikonversi ke berkas `data/pelt.csv` dengan kolom `Year`, `Hare`, dan `Lynx`. Nilai populasi yang masih dalam hitungan satuan penuh dikonversi ke **ribuan kulit** agar konsisten dengan parameter acuan.
2. **Perumusan Model & Solver ODE:** Sistem persamaan diferensial Lotka-Volterra diselesaikan secara numerik menggunakan `scipy.integrate.solve_ivp` (`RK45`) dengan kondisi awal $(x_0, y_0)$ diambil dari tahun pertama (`1845`) pada dataset.
3. **Eksperimen & Auto-Tuning Parameter:** Pengguna dapat menggeser *slider* parameter ($\alpha$, $\beta$, $\delta$, $\gamma$) secara manual untuk mengamati perubahan amplitudo dan fase siklus, menekan tombol *reset* ke parameter awal, atau menjalankan *auto-tuning* berbasis `scipy.optimize.minimize` (`Nelder-Mead`) untuk menekan *error* terhadap data riil.
4. **Visualisasi & Evaluasi:** Hasil simulasi ditampilkan secara berdampingan dalam bentuk grafik *overlay time series* (membandingkan data asli putus-putus dengan simulasi solid) dan *phase portrait* ($x$ vs $y$) beserta titik keseimbangan interior $(x^*, y^*) = (\gamma/\delta, \alpha/\beta)$ serta metrik RMSE.
5. **Persiapan Deployment:** Aplikasi dikemas dalam satu berkas utama `app.py` beserta `requirements.txt` dan berkas data `data/pelt.csv` agar dapat dijalankan secara lokal maupun di-*deploy* ke **Streamlit Community Cloud** melalui repositori GitHub.

---

## 2. Struktur Proyek

```text
TA13_LotkaVolterra_HareLynx/
├── app.py                     # Aplikasi utama Streamlit
├── requirements.txt           # Daftar dependensi Python
├── README.md                  # Dokumentasi proyek dan penjelasan kode
├── TA13_LotkaVolterra-v2.ipynb# Notebook simulasi, RK4 manual, tuning, dan analisis
└── data/
    ├── pelt.rda               # Dataset asli format R
    └── pelt.csv               # Dataset hasil konversi (Year, Hare, Lynx)
```

---

## 3. Penjelasan Setiap Bagian Kode (`app.py`)

### A. Konfigurasi Halaman & Judul Aplikasi

* `st.set_page_config(...)`: Mengatur judul tab browser dan tata letak lebar (`layout="wide"`) agar grafik *time series* dan *phase portrait* dapat tampil sejajar.
* `st.title(...)` & `st.caption(...)`: Menampilkan judul utama, studi kasus *Snowshoe Hare* vs *Canadian Lynx*, rentang tahun data (`1845–1935`), sumber dataset `pelt`, dan satuan ribu kulit.

### B. Pemuatan & Normalisasi Data (`load_pelt_data`)

* `@st.cache_data`: Menyimpan hasil pembacaan CSV di *cache* Streamlit agar data tidak dibaca ulang setiap kali pengguna menggeser *slider* atau menekan tombol.
* `pd.read_csv(csv_path)`: Membaca `data/pelt.csv` dan mengekstrak `Year` (sebagai `int`), `Hare` (mangsa $x$, sebagai `float`), dan `Lynx` (predator $y$, sebagai `float`).
* Konversi satuan: Jika nilai maksimum `Hare` melebihi `500`, nilai `x_data` dan `y_data` dibagi `1000.0` agar berada dalam satuan **ribu kulit**.
* Blok `try ... except`: Menangani kasus jika `data/pelt.csv` belum tersedia atau rusak dengan menampilkan pesan peringatan yang jelas di antarmuka.
* `t_data` & `z0`: Membentuk vektor waktu relatif `t_data = (tahun - tahun[0]).astype(float)` dan kondisi awal `z0 = [float(x_data[0]), float(y_data[0])]`.

### C. Parameter Bawaan & State Aplikasi

* `DEFAULT_PARAMS`: Menyimpan nilai parameter awal (`alpha: 0.531`, `beta: 0.0188`, `delta: 0.0079`, `gamma: 0.358`).
* Inisialisasi `st.session_state`: Memastikan nilai tiap parameter tersimpan di *session state* Streamlit sehingga perubahan dari tombol *reset* atau *auto-tuning* langsung memengaruhi *slider* dan simulasi.

### D. Model Lotka-Volterra & Fungsi Simulasi

* `lotka_volterra(t, z, alpha, beta, delta, gamma)`: Mendefinisikan sistem persamaan diferensial:

  $$
  \frac{dx}{dt} = \alpha x - \beta xy, \qquad \frac{dy}{dt} = \delta xy - \gamma y
  $$
* `jalankan_simulasi(params, t_eval, y0)`: Menjalankan integrator `solve_ivp(..., method="RK45")` pada rentang waktu `t_eval` dengan kondisi awal `y0` dan mengembalikan array populasi mangsa dan predator.

### E. Kontrol Sidebar, Reset & Auto-Tuning

* **Tombol Reset ke Parameter Awal:** Mengembalikan seluruh nilai di `st.session_state` ke `DEFAULT_PARAMS` lalu memanggil `st.rerun()`.
* **Tombol Auto-Tuning (Minimize Error):** Mendefinisikan `loss_fn(p)` yang menghitung jumlah rata-rata kuadrat selisih (*MSE*) antara hasil simulasi pada `t_data` dengan `x_data` dan `y_data` (memberi penalti besar `1e12` jika parameter tidak valid atau menghasilkan nilai non-finit). Optimasi dilakukan dengan `scipy.optimize.minimize(..., method="Nelder-Mead")`, lalu hasilnya dibatasi (`np.clip`) sesuai rentang *slider* dan disimpan ke `st.session_state`.
* **Slider Parameter ($\alpha$, $\beta$, $\delta$, $\gamma$):** Memungkinkan eksperimen langsung terhadap laju pertumbuhan *Hare*, laju predasi, efisiensi pertumbuhan *Lynx*, dan laju kematian *Lynx*.

### F. Perhitungan Metrik & Titik Keseimbangan

* Menghitung `x_sim_data` dan `y_sim_data` pada titik waktu data untuk memperoleh nilai **RMSE Hare** (`rmse_x`) dan **RMSE Lynx** (`rmse_y`).
* Menghitung simulasi pada grid waktu halus `t_halus` (`1000` titik) untuk menghasilkan kurva yang mulus pada grafik.
* Menghitung titik keseimbangan interior `x_eq = gamma / delta` dan `y_eq = alpha / beta`, lalu menampilkannya dalam empat kartu metrik (`st.columns(4)`).

### G. Visualisasi Time Series Overlay, Phase Portrait & Expander Rumus

* **Grafik Time Series (kiri):** Memplot data asli (`--` putus-putus) dan hasil simulasi (`-` solid) untuk *Hare* dan *Lynx* terhadap tahun.
* **Grafik Phase Portrait (kanan):** Memplot lintasan data asli (`o--`), orbit simulasi (`-`), dan titik keseimbangan `(x_eq, y_eq)` (titik merah) pada bidang `Hare` vs `Lynx` tanpa sumbu waktu.
* **Expander Persamaan Model & Makna Parameter:** Menampilkan persamaan LaTeX dan ringkasan arti biologis masing-masing parameter.

---

## 4. Cara Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```