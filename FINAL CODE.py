import streamlit as st
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from io import BytesIO

# ============================================
# CONFIGURATION
# ============================================
st.set_page_config(page_title="Gas Production - Model Selection", layout="wide")

st.title("🌱 Gas Production Analysis")
st.markdown("### Choose your model: Groot or France")

# ============================================
# MODELS
# ============================================

def groot_model(t, A, B, C):
    return A / (1 + (B / t) ** C)

def france_model(t, A, k, L):
    t_adj = np.maximum(t - L, 0)
    return A * (1 - np.exp(-k * t_adj))

# ============================================
# FITTING FUNCTIONS
# ============================================

def fit_groot(temps, pg):
    mask = temps > 0.1
    t = np.array(temps[mask])
    y = np.array(pg[mask])
    if len(t) < 4:
        return [np.nan, np.nan, np.nan], 0
    p0 = [max(y) * 1.2, np.median(t) * 0.8, 2.0]
    bounds = ([0, 0, 0.1], [np.inf, np.inf, 10])
    try:
        popt, _ = curve_fit(groot_model, t, y, p0=p0, maxfev=5000, bounds=bounds)
        y_pred = groot_model(t, *popt)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        return popt, r2
    except:
        return [np.nan, np.nan, np.nan], 0

def fit_france(temps, pg):
    mask = temps > 0.1
    t = np.array(temps[mask])
    y = np.array(pg[mask])
    if len(t) < 4:
        return [np.nan, np.nan, np.nan], 0
    p0 = [max(y) * 1.2, 0.05, 0.5]
    bounds = ([0, 0, 0], [np.inf, np.inf, max(t)])
    try:
        popt, _ = curve_fit(france_model, t, y, p0=p0, maxfev=5000, bounds=bounds)
        y_pred = france_model(t, *popt)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        return popt, r2
    except:
        return [np.nan, np.nan, np.nan], 0

# ============================================
# PARSE FUNCTION
# ============================================

def parse_number(text):
    text = text.strip().replace(',', '.')
    try:
        return float(text)
    except:
        return np.nan

# ============================================
# DATA INPUT
# ============================================

st.subheader("1. Enter your PG data (ml/g MS)")

col1, col2 = st.columns(2)

with col1:
    times_input = st.text_area("Times (h)", "0\n2\n4\n6\n8\n10\n12\n24\n48\n72", height=150)

with col2:
    pg_input = st.text_area("PG recorded (ml/g MS)", "0\n8.3\n17.6\n27.8\n38.1\n45.2\n56.5\n84.7\n98.1\n102.6", height=150)

# ============================================
# MODEL SELECTION
# ============================================

st.subheader("2. Select Model")

model_choice = st.radio(
    "Choose the model you want to use:",
    ["Groot (sigmoidal)", "France (exponential with lag)"],
    index=0
)

# ============================================
# PROCESS BUTTON
# ============================================

if st.button("🚀 Run Selected Model", type="primary"):
    
    try:
        times = np.array([parse_number(x) for x in times_input.strip().split('\n') if x.strip()])
        pg_recorded = np.array([parse_number(x) for x in pg_input.strip().split('\n') if x.strip()])
        
        if len(times) != len(pg_recorded):
            st.error("❌ Number of time points and PG values must match.")
            st.stop()
        
        mask = times > 0.1
        times_filtered = times[mask]
        pg_filtered = pg_recorded[mask]
        
        if len(times_filtered) < 4:
            st.error("❌ Need at least 4 data points after removing 0h.")
            st.stop()
        
        st.success(f"✅ Data loaded: {len(times)} points")
        
    except Exception as e:
        st.error(f"❌ Error parsing data: {e}")
        st.stop()
    
    # Fit selected model
    with st.spinner(f"Fitting {model_choice}..."):
        if model_choice == "Groot (sigmoidal)":
            params, r2 = fit_groot(times_filtered, pg_filtered)
            if np.isnan(params[0]):
                st.error("❌ Groot model fitting failed. Try France model.")
                st.stop()
            A, B, C = params
            G24 = groot_model(24, A, B, C)
            half_time = B if C > 1 else np.nan
            params_display = {
                "Model": "Groot",
                "A (ml/g MS)": f"{A:.1f}",
                "B (h)": f"{B:.2f}",
                "C": f"{C:.3f}",
                "Half-time (h)": f"{half_time:.1f}" if not np.isnan(half_time) else "Not applicable",
                "G24 (ml/g MS)": f"{G24:.1f}",
                "R²": f"{r2:.4f}"
            }
        else:  # France model
            params, r2 = fit_france(times_filtered, pg_filtered)
            if np.isnan(params[0]):
                st.error("❌ France model fitting failed.")
                st.stop()
            A, k, L = params
            G24 = france_model(24, A, k, L)
            half_time = (np.log(2) / k) + L if k > 0 else np.nan
            params_display = {
                "Model": "France",
                "A (ml/g MS)": f"{A:.1f}",
                "k (per h)": f"{k:.3f}",
                "Lag time (h)": f"{L:.2f}",
                "Half-time (h)": f"{half_time:.1f}" if not np.isnan(half_time) else "Not applicable",
                "G24 (ml/g MS)": f"{G24:.1f}",
                "R²": f"{r2:.4f}"
            }
    
    # ============================================
    # DISPLAY RESULTS
    # ============================================
    
    st.subheader("3. Results")
    
    df_params = pd.DataFrame(list(params_display.items()), columns=["Parameter", "Value"])
    st.dataframe(df_params, use_container_width=True)
    
    # ============================================
    # PLOT
    # ============================================
    
    st.subheader("4. Graph - Recorded vs Fitted")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(times, pg_recorded, 'o', color='#2F5597', markersize=8, label='Recorded')
    
    t_fit = np.linspace(0, max(times), 200)
    if model_choice == "Groot (sigmoidal)":
        pg_fit = groot_model(t_fit, A, B, C)
    else:
        pg_fit = france_model(t_fit, A, k, L)
    
    ax.plot(t_fit, pg_fit, '-', color='#C0504D', linewidth=2.5, label=f'{model_choice} (R²={r2:.4f})')
    
    ax.set_xlabel('Time (h)')
    ax.set_ylabel('PG (ml/g MS)')
    ax.set_title(f'Gas Production - {model_choice}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    
    # ============================================
    # EXPORT
    # ============================================
    
    st.subheader("5. Export Graph")
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=300, bbox_inches='tight')
    buf.seek(0)
    st.download_button(
        label="📥 Download graph (PNG)",
        data=buf,
        file_name="gas_production_graph.png",
        mime="image/png"
    )