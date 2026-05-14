"""
Streamlit App — Fuzzy Expert System Mamdani untuk Smart Grid Stability
=======================================================================
Sistem pakar fuzzy berbasis 16 rule yang membaca konfigurasi dari
`fuzzy_es_config.json` (di-export dari notebook UTS).

Run lokal:
    streamlit run app.py
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import skfuzzy as fuzz
from skfuzzy import control as ctrl


# =============================================================================
# 1. KONFIGURASI HALAMAN
# =============================================================================
st.set_page_config(
    page_title="Fuzzy ES — Smart Grid Stability",
    page_icon="⚡",
    layout="wide",
)


# =============================================================================
# 2. BANGUN SISTEM FUZZY DARI JSON (di-cache supaya hanya dibangun sekali)
# =============================================================================
@st.cache_resource
def build_fuzzy_system(config_path: str = "fuzzy_es_config.json"):
    """Bangun Mamdani Control System dari file konfigurasi JSON."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    mf_cfg = cfg["membership_functions"]

    # ---- Antecedent (input) ----
    avg_tau = ctrl.Antecedent(np.arange(0, 10.01, 0.05), "avg_tau")
    avg_g   = ctrl.Antecedent(np.arange(0, 1.001, 0.005), "avg_g")
    total_p = ctrl.Antecedent(np.arange(0, 14.01, 0.05), "total_p")

    # ---- Consequent (output) ----
    stability = ctrl.Consequent(np.arange(0, 1.001, 0.005), "stability")

    # ---- Triangular MF dari JSON ----
    for term in ["fast", "medium", "slow"]:
        avg_tau[term] = fuzz.trimf(avg_tau.universe, mf_cfg["avg_tau"][term])
    for term in ["low", "medium", "high"]:
        avg_g[term] = fuzz.trimf(avg_g.universe, mf_cfg["avg_g"][term])
    for term in ["light", "normal", "heavy"]:
        total_p[term] = fuzz.trimf(total_p.universe, mf_cfg["total_p"][term])
    for term in ["unstable", "marginal", "stable"]:
        stability[term] = fuzz.trimf(stability.universe, mf_cfg["stability"][term])

    # ---- Bangun rule base dari JSON ----
    var_map = {"avg_tau": avg_tau, "avg_g": avg_g, "total_p": total_p}
    rules = []
    for r in cfg["rules"]:
        antecedent = None
        for var_name, term in r["if"].items():
            piece = var_map[var_name][term]
            antecedent = piece if antecedent is None else antecedent & piece
        consequent = stability[r["then"]["stability"]]
        rules.append(ctrl.Rule(antecedent, consequent))

    ctrl_system = ctrl.ControlSystem(rules)

    return {
        "cfg": cfg,
        "avg_tau": avg_tau,
        "avg_g": avg_g,
        "total_p": total_p,
        "stability": stability,
        "rules_cfg": cfg["rules"],
        "system": ctrl_system,
        "threshold": cfg["metadata"]["threshold"],
    }


# =============================================================================
# 3. FUNGSI INFERENSI
# =============================================================================
def predict(system, tau_list, p_list, g_list):
    """Lakukan inferensi Mamdani dari 12 fitur input."""
    # Feature engineering: agregasi 12 → 3
    at = float(np.mean(tau_list))
    ag = float(np.mean(g_list))
    tp = float(sum(abs(x) for x in p_list))

    sim = ctrl.ControlSystemSimulation(system["system"])
    try:
        sim.input["avg_tau"] = at
        sim.input["avg_g"]   = ag
        sim.input["total_p"] = tp
        sim.compute()
        z = float(sim.output["stability"])
    except (KeyError, ValueError):
        z = 0.5  # fallback bila tidak ada rule yang firing

    # Hitung derajat keanggotaan (untuk eksplainability)
    mu = {}
    for vname, vobj, val in [
        ("avg_tau", system["avg_tau"], at),
        ("avg_g",   system["avg_g"],   ag),
        ("total_p", system["total_p"], tp),
    ]:
        mu[vname] = {
            t: float(fuzz.interp_membership(vobj.universe, vobj[t].mf, val))
            for t in vobj.terms
        }

    return {
        "aggregated": {"avg_tau": at, "avg_g": ag, "total_p": tp},
        "stability_index": z,
        "memberships": mu,
    }


def alert_zone(z: float):
    """3-zona peringatan dari stability index."""
    if z > 0.7:
        return ("🟢  STATUS HIJAU — Jaringan Aman", "success")
    elif z > 0.3:
        return ("🟡  ALERT KUNING — Waspada", "warning")
    else:
        return ("🔴  ALERT MERAH — Jaringan Tidak Stabil", "error")


def compute_firing(system, mu):
    """Hitung firing strength tiap rule (untuk auditability)."""
    rows = []
    for r in system["rules_cfg"]:
        strengths = [mu[v][t] for v, t in r["if"].items()]
        fs = float(min(strengths))  # AND = min
        rows.append({
            "ID": f"R{r['id']}",
            "IF avg_tau": r["if"]["avg_tau"],
            "IF avg_g":   r["if"]["avg_g"],
            "IF total_p": r["if"]["total_p"],
            "THEN stability": r["then"]["stability"],
            "Firing Strength": round(fs, 4),
        })
    return pd.DataFrame(rows)


# =============================================================================
# 4. HEADER
# =============================================================================
st.title("⚡  Fuzzy Expert System — Smart Grid Stability")
st.markdown(
    "Sistem pakar fuzzy **Mamdani** untuk klasifikasi stabilitas jaringan "
    "listrik 4-simpul (Decentral Smart Grid Control). Input: 12 fitur "
    "diagregasi menjadi 3 fitur (`avg_tau`, `avg_g`, `total_p`), "
    "diproses oleh 16 rule IF-THEN, defuzzifikasi **centroid (COG)**."
)

# Load sistem
try:
    system = build_fuzzy_system()
except FileNotFoundError:
    st.error("❌  File `fuzzy_es_config.json` tidak ditemukan. "
             "Letakkan di folder yang sama dengan `app.py`.")
    st.stop()

cfg = system["cfg"]


# =============================================================================
# 5. SIDEBAR — INPUT 12 FITUR
# =============================================================================
st.sidebar.header("📥  Input 12 Fitur Jaringan")
st.sidebar.caption("Atur nilai untuk tiap simpul (node 1–4)")

# Default values dari contoh di notebook (mode `explain=True`)
DEFAULT_TAU = [2.5, 3.1, 8.2, 4.5]
DEFAULT_P   = [3.2, -1.0, -0.8, -1.4]
DEFAULT_G   = [0.65, 0.85, 0.72, 0.45]

st.sidebar.subheader("τ — Waktu Reaksi (detik)")
tau = [
    st.sidebar.slider(
        f"τ{i+1}", 0.5, 10.0, DEFAULT_TAU[i], 0.1, key=f"tau{i}"
    ) for i in range(4)
]

st.sidebar.subheader("p — Daya Nominal")
p = [
    st.sidebar.slider(
        f"p{i+1}", -3.0, 6.0, DEFAULT_P[i], 0.1, key=f"p{i}"
    ) for i in range(4)
]
st.sidebar.caption("Konvensi: p>0 = generator, p<0 = beban")

st.sidebar.subheader("g — Elastisitas Harga")
g = [
    st.sidebar.slider(
        f"g{i+1}", 0.0, 1.0, DEFAULT_G[i], 0.01, key=f"g{i}"
    ) for i in range(4)
]

st.sidebar.divider()
predict_btn = st.sidebar.button(
    "🔮  Prediksi Stabilitas", type="primary", use_container_width=True
)

st.sidebar.divider()
st.sidebar.markdown(
    f"**Performa pada Test Set**\n\n"
    f"- Accuracy : `{cfg['metadata']['metrics_test']['Accuracy']:.3f}`\n"
    f"- F1-Score : `{cfg['metadata']['metrics_test']['F1-Score']:.3f}`\n"
    f"- ROC-AUC  : `{cfg['metadata']['metrics_test']['ROC-AUC']:.3f}`\n"
)


# =============================================================================
# 6. MAIN PANEL — HASIL
# =============================================================================
# Jalankan prediksi pada load pertama atau saat tombol diklik
if predict_btn or "result" not in st.session_state:
    st.session_state["result"] = predict(system, tau, p, g)

result = st.session_state["result"]
z      = result["stability_index"]
thr    = system["threshold"]
pred   = "STABLE" if z > thr else "UNSTABLE"
zone_text, zone_kind = alert_zone(z)


# ---- Baris 1: hasil utama ----
st.header("🎯  Hasil Prediksi")
c1, c2, c3 = st.columns(3)
c1.metric("Stability Index", f"{z:.4f}", help="Output kontinu Fuzzy ES, rentang [0, 1]")
c2.metric("Klasifikasi", pred, delta=f"threshold = {thr:.2f}")
c3.metric("Defuzzifikasi", cfg["metadata"]["defuzzification"])

# Alert zone
if zone_kind == "success":
    st.success(zone_text)
elif zone_kind == "warning":
    st.warning(zone_text)
else:
    st.error(zone_text)


# ---- Baris 2: fitur agregat ----
st.subheader("📊  Fitur Agregat (Feature Engineering 12 → 3)")
agg = result["aggregated"]
a1, a2, a3 = st.columns(3)
a1.metric("avg_tau  =  mean(τ₁..τ₄)", f"{agg['avg_tau']:.3f} detik")
a2.metric("avg_g  =  mean(g₁..g₄)",   f"{agg['avg_g']:.3f}")
a3.metric("total_p  =  Σ|pᵢ|",        f"{agg['total_p']:.3f}")


# ---- Tabs: detail eksplainability ----
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍  Fuzzification",
    "⚙️  Rule Firing",
    "📈  Membership Functions",
    "📜  Rule Base",
])

with tab1:
    st.markdown("**Derajat keanggotaan tiap variabel** terhadap label fuzzy-nya:")
    mu_df = pd.DataFrame(result["memberships"]).T.round(4)
    st.dataframe(mu_df, use_container_width=True)
    st.caption("Nilai 0 = tidak masuk himpunan, 1 = penuh masuk himpunan. "
               "Sifat partial membership inilah yang membedakan fuzzy dari klasifikasi biner.")

with tab2:
    fire_df = compute_firing(system, result["memberships"])
    fired   = fire_df[fire_df["Firing Strength"] > 0].sort_values(
        "Firing Strength", ascending=False
    )
    st.markdown(f"**{len(fired)}** dari **{len(fire_df)}** rule aktif "
                f"(firing strength > 0). Diurutkan dari yang paling dominan:")
    st.dataframe(fired, use_container_width=True, hide_index=True)

    if len(fired) > 0:
        fig, ax = plt.subplots(figsize=(9, max(2.5, 0.35 * len(fired))))
        color_map = {"stable": "#2E7D32", "marginal": "#F57C00", "unstable": "#C62828"}
        colors = [color_map[c] for c in fired["THEN stability"]]
        ax.barh(fired["ID"], fired["Firing Strength"], color=colors)
        ax.invert_yaxis()
        ax.set_xlabel("Firing Strength")
        ax.set_title("Rule Dominan pada Inferensi Ini")
        ax.grid(axis="x", alpha=0.3)
        st.pyplot(fig)

with tab3:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    var_plot = [
        (system["avg_tau"],   agg["avg_tau"], "avg_tau (detik)"),
        (system["avg_g"],     agg["avg_g"],   "avg_g"),
        (system["total_p"],   agg["total_p"], "total_p"),
        (system["stability"], z,              "stability (output)"),
    ]
    for ax, (var, val, title) in zip(axes.flatten(), var_plot):
        for term in var.terms:
            ax.plot(var.universe, var[term].mf, label=term, linewidth=2)
        ax.axvline(val, color="red", linestyle="--", linewidth=1.5,
                   label=f"input = {val:.3f}")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.05, 1.1)
    plt.tight_layout()
    st.pyplot(fig)
    st.caption("Garis merah putus-putus = posisi input/output saat ini "
               "di atas himpunan fuzzy-nya.")

with tab4:
    st.markdown("**16 Rule IF-THEN** yang membentuk basis pengetahuan sistem:")
    base_df = pd.DataFrame(system["rules_cfg"])
    show = pd.DataFrame({
        "ID":      base_df["id"].map(lambda x: f"R{x}"),
        "avg_tau": base_df["if"].map(lambda x: x["avg_tau"]),
        "avg_g":   base_df["if"].map(lambda x: x["avg_g"]),
        "total_p": base_df["if"].map(lambda x: x["total_p"]),
        "→ stability": base_df["then"].map(lambda x: x["stability"]),
    })
    st.dataframe(show, use_container_width=True, hide_index=True)


# =============================================================================
# 7. FOOTER
# =============================================================================
st.divider()
st.caption(
    f"**Metode:** {cfg['metadata']['inference_type']}  ·  "
    f"**Defuzzifikasi:** {cfg['metadata']['defuzzification']}  ·  "
    f"**Rule base:** {len(cfg['rules'])} aturan  ·  "
    f"**Konfigurasi:** `{cfg['metadata']['created_at'][:10]}`"
)
st.caption("Mata Kuliah Sistem Cerdas (KBIS) — Fuzzy Expert System untuk "
           "klasifikasi stabilitas Smart Grid (UCI Electrical Grid Stability "
           "Simulated Dataset).")
