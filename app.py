import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import streamlit as st

st.set_page_config(
    page_title="TA-13 — Simulasi Lotka-Volterra (Hare vs Lynx)",
    layout="wide",
)

st.title("Simulasi Predator-Prey (Lotka-Volterra): Snowshoe Hare vs Canadian Lynx")
st.caption(
    "Data Hudson's Bay Company (1845–1935) • Dataset `pelt` (`tsibbledata`) • Satuan: Ribu Kulit"
)


@st.cache_data
def load_pelt_data(csv_path: str = "data/pelt.csv"):
    df = pd.read_csv(csv_path)
    tahun = df["Year"].values.astype(int)
    x_data = df["Hare"].values.astype(float)
    y_data = df["Lynx"].values.astype(float)

    # Jika nilai masih dalam satuan penuh (bukan ribuan), konversi ke ribuan kulit
    if np.max(x_data) > 500:
        x_data = x_data / 1000.0
        y_data = y_data / 1000.0

    return tahun, x_data, y_data


try:
    tahun, x_data, y_data = load_pelt_data("data/pelt.csv")
except FileNotFoundError:
    st.error(
        "File `data/pelt.csv` belum ditemukan. Jalankan terlebih dahulu cell konversi di "
        "`TA13_LotkaVolterra.ipynb` agar `data/pelt.rda` tersimpan menjadi `data/pelt.csv`."
    )
    st.stop()
except Exception as e:
    st.error(f"Terjadi kesalahan saat membaca `data/pelt.csv`: {e}")
    st.stop()

t_data = (tahun - tahun[0]).astype(float)
z0 = [float(x_data[0]), float(y_data[0])]

# Parameter awal dari TP-13: alpha, beta, delta, gamma
DEFAULT_PARAMS = {
    "alpha": 0.531,
    "beta": 0.0188,
    "delta": 0.0079,
    "gamma": 0.358,
}

for k, v in DEFAULT_PARAMS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def lotka_volterra(t, z, alpha, beta, delta, gamma):
    x, y = z
    dxdt = alpha * x - beta * x * y
    dydt = delta * x * y - gamma * y
    return [dxdt, dydt]


def jalankan_simulasi(params, t_eval, y0):
    alpha, beta, delta, gamma = params
    sol = solve_ivp(
        lotka_volterra,
        t_span=(t_eval[0], t_eval[-1]),
        y0=y0,
        args=(alpha, beta, delta, gamma),
        t_eval=t_eval,
        method="RK45",
    )
    return sol.y[0], sol.y[1]


# Sidebar: Tuning & Tombol Bantu
st.sidebar.header("Pengaturan & Tuning Parameter")

if st.sidebar.button("Reset ke Parameter Awal (TP-13)"):
    for k, v in DEFAULT_PARAMS.items():
        st.session_state[k] = v
    st.rerun()

if st.sidebar.button("Auto-Tuning (Minimize Error)"):
    def loss_fn(p):
        if any(val <= 0 for val in p):
            return 1e12
        try:
            x_s, y_s = jalankan_simulasi(p, t_data, z0)
            if (
                len(x_s) != len(x_data)
                or np.any(~np.isfinite(x_s))
                or np.any(~np.isfinite(y_s))
            ):
                return 1e12
            return float(
                np.mean((x_s - x_data) ** 2) + np.mean((y_s - y_data) ** 2)
            )
        except Exception:
            return 1e12

    init_p = [
        st.session_state["alpha"],
        st.session_state["beta"],
        st.session_state["delta"],
        st.session_state["gamma"],
    ]
    res = minimize(
        loss_fn, x0=init_p, method="Nelder-Mead", options={"maxiter": 4000}
    )
    a_opt, b_opt, d_opt, g_opt = res.x
    st.session_state["alpha"] = float(np.clip(a_opt, 0.05, 1.50))
    st.session_state["beta"] = float(np.clip(b_opt, 0.001, 0.080))
    st.session_state["delta"] = float(np.clip(d_opt, 0.001, 0.050))
    st.session_state["gamma"] = float(np.clip(g_opt, 0.05, 1.50))
    st.rerun()

alpha = st.sidebar.slider("α (Pertumbuhan Hare)", 0.05, 1.50, key="alpha", step=0.005)
beta = st.sidebar.slider("β (Laju Predasi)", 0.001, 0.080, key="beta", step=0.0005)
delta = st.sidebar.slider("δ (Pertumbuhan Lynx)", 0.001, 0.050, key="delta", step=0.0005)
gamma = st.sidebar.slider("γ (Kematian Lynx)", 0.05, 1.50, key="gamma", step=0.005)

params_aktif = [alpha, beta, delta, gamma]

# Simulasi pada titik data (untuk evaluasi error) dan grid halus (untuk plot)
x_sim_data, y_sim_data = jalankan_simulasi(params_aktif, t_data, z0)
rmse_x = float(np.sqrt(np.mean((x_sim_data - x_data) ** 2)))
rmse_y = float(np.sqrt(np.mean((y_sim_data - y_data) ** 2)))

t_halus = np.linspace(t_data[0], t_data[-1], 1000)
tahun_halus = tahun[0] + t_halus
x_sim, y_sim = jalankan_simulasi(params_aktif, t_halus, z0)

x_eq = gamma / delta
y_eq = alpha / beta

# Metrik Ringkasan
c1, c2, c3, c4 = st.columns(4)
c1.metric("Kondisi Awal (x₀, y₀)", f"({z0[0]:.2f}, {z0[1]:.2f})")
c2.metric("Titik Keseimbangan (x*, y*)", f"({x_eq:.1f}, {y_eq:.1f})")
c3.metric("RMSE Hare (Mangsa)", f"{rmse_x:.2f} ribu")
c4.metric("RMSE Lynx (Predator)", f"{rmse_y:.2f} ribu")

# Visualisasi: Time Series Overlay & Phase Portrait
col_ts, col_pp = st.columns([1.35, 1.0])

with col_ts:
    fig1, ax1 = plt.subplots(figsize=(7.5, 4.6))
    ax1.plot(
        tahun, x_data, "--", color="#1f77b4", alpha=0.85, label="Hare Asli (Data)"
    )
    ax1.plot(
        tahun, y_data, "--", color="#ff7f0e", alpha=0.85, label="Lynx Asli (Data)"
    )
    ax1.plot(
        tahun_halus, x_sim, "-", color="#1f77b4", linewidth=2, label="Hare Simulasi"
    )
    ax1.plot(
        tahun_halus, y_sim, "-", color="#ff7f0e", linewidth=2, label="Lynx Simulasi"
    )
    ax1.set_title(
        "Perbandingan Time Series: Data Asli (Putus-Putus) vs Simulasi (Solid)"
    )
    ax1.set_xlabel("Tahun")
    ax1.set_ylabel("Populasi (ribu kulit)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig1)

with col_pp:
    fig2, ax2 = plt.subplots(figsize=(5.5, 4.6))
    ax2.plot(
        x_data,
        y_data,
        "o--",
        color="gray",
        alpha=0.5,
        markersize=3,
        label="Lintasan Data Asli",
    )
    ax2.plot(
        x_sim, y_sim, "-", color="#2b6cb0", linewidth=2, label="Orbit Simulasi"
    )
    ax2.scatter(
        [x_eq],
        [y_eq],
        color="red",
        s=75,
        zorder=5,
        label=f"Ekuilibrium ({x_eq:.1f}, {y_eq:.1f})",
    )
    ax2.set_title("Phase Portrait (Hare vs Lynx)")
    ax2.set_xlabel("Populasi Mangsa - Hare (ribu kulit)")
    ax2.set_ylabel("Populasi Predator - Lynx (ribu kulit)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig2)

with st.expander("Lihat Persamaan Model & Makna Parameter"):
    st.latex(r"\frac{dx}{dt} = \alpha x - \beta xy")
    st.latex(r"\frac{dy}{dt} = \delta xy - \gamma y")
    st.markdown(
        "- **α (alpha):** Laju pertumbuhan alami mangsa (*snowshoe hare*)\n"
        "- **β (beta):** Laju penurunan mangsa akibat interaksi predasi\n"
        "- **δ (delta):** Efisiensi pertumbuhan predator (*canadian lynx*) dari konsumsi mangsa\n"
        "- **γ (gamma):** Laju kematian alami predator saat mangsa sedikit"
    )
