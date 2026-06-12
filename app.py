"""
Air Quality Prediction — Streamlit App
Group 01 | ITC — AMS Department
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings("ignore")


from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix,
)

# ─────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Air Quality Predictor",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    .header-banner {
        background: linear-gradient(135deg, #1D9E75 0%, #0F6E56 100%);
        color: white;
        padding: 24px 28px;
        border-radius: 14px;
        margin-bottom: 24px;
    }
    .section-divider { border: none; border-top: 2px solid #eee; margin: 24px 0; }
    .model-source-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────
AQI_INFO = {
    "Good":        {"color": "#009966", "emoji": "✅", "health": "Air quality is satisfactory. Enjoy outdoor activities!"},
    "Satisfactory":{"color": "#99CC00", "emoji": "🟢", "health": "Air quality is acceptable for most people."},
    "Moderate":    {"color": "#FFDE33", "emoji": "🟡", "health": "Unusually sensitive people should consider reducing prolonged exertion."},
    "Poor":        {"color": "#FF9933", "emoji": "🟠", "health": "Everyone may begin to experience health effects. Limit prolonged outdoor exertion."},
    "Very Poor":   {"color": "#CC0033", "emoji": "🔴", "health": "Health warnings. Everyone should avoid all outdoor exertion."},
    "Severe":      {"color": "#660099", "emoji": "🟣", "health": "Health alert! Everyone should avoid all outdoor activities."},
}

AQI_RANGES = {
    "Good": (0, 50), "Satisfactory": (51, 100), "Moderate": (101, 200),
    "Poor": (201, 300), "Very Poor": (301, 400), "Severe": (401, 500),
}

CITIES = [
    'Ahmedabad','Aizawl','Amaravati','Amritsar','Bengaluru','Bhopal',
    'Brajrajnagar','Chandigarh','Chennai','Coimbatore','Delhi','Ernakulam',
    'Gurugram','Guwahati','Hyderabad','Jaipur','Jorapokhar','Kochi','Kolkata',
    'Lucknow','Mumbai','Patna','Shillong','Talcher','Thiruvananthapuram','Visakhapatnam',
]

PKL_FILES = ["rf_reg.pkl", "rf_clf.pkl", "scaler.pkl", "le_city.pkl", "le_aqi.pkl"]

# ─────────────────────────────────────────────────────────
# MODEL LOADING — PKL first, then retrain
# ─────────────────────────────────────────────────────────
def pkls_exist():
    return all(os.path.exists(f) for f in PKL_FILES)

@st.cache_resource(show_spinner="📦 Loading saved models from .pkl files…")
def load_from_pkl(csv_path: str):
    """Load pre-trained models saved by the notebook via joblib.dump()."""
    rf_reg  = joblib.load("rf_reg.pkl")
    rf_clf  = joblib.load("rf_clf.pkl")
    scaler  = joblib.load("scaler.pkl")
    le_city = joblib.load("le_city.pkl")
    le_aqi  = joblib.load("le_aqi.pkl")

    # Still need the CSV for Data Explorer & test set metrics
    df = _prepare_df(csv_path)
    X_cols, X_test_s, y_test_reg, y_test_clf = _build_test_set(df, scaler, le_city, le_aqi)

    return {
        "rf_reg": rf_reg, "rf_clf": rf_clf,
        "scaler": scaler, "le_city": le_city, "le_aqi": le_aqi,
        "X_cols": X_cols, "df": df,
        "X_test_s": X_test_s, "y_test_reg": y_test_reg, "y_test_clf": y_test_clf,
        "source": "pkl",
    }

@st.cache_resource(show_spinner="🔄 No .pkl files found — training from scratch… (takes ~2 min)")
def train_from_scratch(csv_path: str):
    """Retrain everything from the CSV when no .pkl files are present."""
    df = _prepare_df(csv_path)

    le_city = LabelEncoder()
    le_aqi  = LabelEncoder()
    df_model = df.drop(columns=["Date"]).copy()
    df_model["City"] = le_city.fit_transform(df_model["City"])
    df_model["AQI_Bucket_Encoded"] = le_aqi.fit_transform(df_model["AQI_Bucket"])
    df_model = df_model.drop(columns=["AQI_Bucket"])

    X = df_model.drop(columns=["AQI", "AQI_Bucket_Encoded"])
    y_reg = df_model["AQI"]
    y_clf = df_model["AQI_Bucket_Encoded"]

    X_train, X_test, y_train_reg, y_test_reg = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )
    y_train_clf = y_clf.loc[y_train_reg.index]
    y_test_clf  = y_clf.loc[y_test_reg.index]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    rf_reg = RandomForestRegressor(
        n_estimators=200, max_depth=20, min_samples_split=5,
        min_samples_leaf=2, random_state=42, n_jobs=-1,
    )
    rf_reg.fit(X_train_s, y_train_reg)

    rf_clf = RandomForestClassifier(
        n_estimators=200, max_depth=20, min_samples_split=5,
        min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1,
    )
    rf_clf.fit(X_train_s, y_train_clf)

    return {
        "rf_reg": rf_reg, "rf_clf": rf_clf,
        "scaler": scaler, "le_city": le_city, "le_aqi": le_aqi,
        "X_cols": list(X.columns), "df": df,
        "X_test_s": X_test_s, "y_test_reg": y_test_reg, "y_test_clf": y_test_clf,
        "source": "retrained",
    }

def _prepare_df(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.drop(columns=["Xylene", "PM10", "NH3"], errors="ignore")
    for col in df.columns:
        if col in ["City", "Date"]:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])
    df["Year"]       = df["Date"].dt.year
    df["Month"]      = df["Date"].dt.month
    df["DayOfWeek"]  = df["Date"].dt.dayofweek
    df["IsWeekend"]  = (df["DayOfWeek"] >= 5).astype(int)
    df["PM2.5_7D_Mean"] = (
        df.sort_values("Date")
          .groupby("City")["PM2.5"]
          .transform(lambda x: x.rolling(7, min_periods=1).mean())
    )
    return df

def _build_test_set(df, scaler, le_city, le_aqi):
    df_model = df.drop(columns=["Date"]).copy()
    df_model["City"] = le_city.transform(df_model["City"])
    df_model["AQI_Bucket_Encoded"] = le_aqi.transform(df_model["AQI_Bucket"])
    df_model = df_model.drop(columns=["AQI_Bucket"])
    X = df_model.drop(columns=["AQI", "AQI_Bucket_Encoded"])
    y_reg = df_model["AQI"]
    y_clf = df_model["AQI_Bucket_Encoded"]
    _, X_test, _, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    y_test_clf = y_clf.loc[y_test_reg.index]
    X_test_s = scaler.transform(X_test)
    return list(X.columns), X_test_s, y_test_reg, y_test_clf

# ─────────────────────────────────────────────────────────
# GAUGE CHART
# ─────────────────────────────────────────────────────────
def draw_gauge(aqi_value: float, category: str):
    fig, ax = plt.subplots(figsize=(5, 3), subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor("white")
    segments = [(0,50,"#009966"),(51,100,"#99CC00"),(101,200,"#FFDE33"),
                (201,300,"#FF9933"),(301,400,"#CC0033"),(401,500,"#660099")]
    total = 500
    for lo, hi, color in segments:
        start = np.pi - (lo / total) * np.pi
        end   = np.pi - (hi / total) * np.pi
        ax.barh(1, start - end, left=end, height=0.4, color=color, edgecolor="white", linewidth=1)
    needle_angle = np.pi - (min(aqi_value, 500) / total) * np.pi
    ax.annotate("", xy=(needle_angle, 0.95), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#333", lw=2))
    ax.set_ylim(0, 1.6); ax.set_xlim(0, np.pi)
    ax.set_theta_zero_location("W"); ax.set_theta_direction(-1); ax.axis("off")
    color = AQI_INFO.get(category, {}).get("color", "#555")
    ax.text(np.pi/2, 0.2, f"AQI: {aqi_value:.0f}", ha="center", va="center",
            fontsize=18, fontweight="bold", color=color, transform=ax.transData)
    ax.text(np.pi/2, -0.18, category, ha="center", va="center",
            fontsize=11, color=color, transform=ax.transData)
    labels = ["Good","Satisf.","Moderate","Poor","V.Poor","Severe"]
    angles = [np.pi-(25/500)*np.pi, np.pi-(75/500)*np.pi, np.pi-(150/500)*np.pi,
              np.pi-(250/500)*np.pi, np.pi-(350/500)*np.pi, np.pi-(450/500)*np.pi]
    for ang, lbl in zip(angles, labels):
        ax.text(ang, 1.35, lbl, ha="center", va="center", fontsize=7, color="#555")
    plt.tight_layout()
    return fig

# ─────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌫️ Air Quality App")
    st.markdown("**Group 01 | ITC — AMS**")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["🔮 Predict AQI", "📊 Data Explorer", "🌲 Model Info"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**📂 Data & Model Files**")
    csv_file = st.file_uploader("Upload `city_day.csv`", type=["csv"])

    st.markdown("**Or upload pre-trained `.pkl` files:**")
    pkl_uploads = st.file_uploader(
        "Upload `.pkl` files (rf_reg, rf_clf, scaler, le_city, le_aqi)",
        type=["pkl"], accept_multiple_files=True,
    )

    # Save uploaded pkl files to disk
    if pkl_uploads:
        for f in pkl_uploads:
            with open(f.name, "wb") as out:
                out.write(f.read())
        st.success(f"✅ {len(pkl_uploads)} model file(s) saved!")

    st.markdown("---")
    # Show model source status
    if pkls_exist():
        st.markdown(
            "<span class='model-source-badge' style='background:#d4edda;color:#155724'>"
            "✅ Using saved .pkl models</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<span class='model-source-badge' style='background:#fff3cd;color:#856404'>"
            "⚠️ Will retrain (no .pkl files)</span>",
            unsafe_allow_html=True,
        )

# ─────────────────────────────────────────────────────────
# RESOLVE CSV PATH
# ─────────────────────────────────────────────────────────
csv_path = None
if csv_file is not None:
    tmp_path = "/tmp/city_day_uploaded.csv"
    with open(tmp_path, "wb") as f:
        f.write(csv_file.read())
    csv_path = tmp_path
elif os.path.exists("city_day.csv"):
    csv_path = "city_day.csv"

# ─────────────────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────────────────
models = None
if csv_path:
    if pkls_exist():
        models = load_from_pkl(csv_path)
    else:
        models = train_from_scratch(csv_path)

# ─────────────────────────────────────────────────────────
# PAGE 1 — PREDICT AQI
# ─────────────────────────────────────────────────────────
if page == "🔮 Predict AQI":
    st.markdown("""
    <div class="header-banner">
        <h2 style="margin:0;color:white">🔮 Predict Air Quality Index</h2>
        <p style="margin:6px 0 0;color:#d0ede5;font-size:14px">
            Enter pollutant values below to predict the AQI level for any Indian city.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.subheader("📍 Location & Time")
        city        = st.selectbox("City", CITIES, index=CITIES.index("Delhi"))
        year        = st.slider("Year",  2015, 2025, 2022)
        month       = st.slider("Month", 1, 12, 6, help="1=Jan … 12=Dec")
        day_of_week = st.slider("Day of Week", 0, 6, 2, help="0=Mon … 6=Sun")
        is_weekend  = 1 if day_of_week >= 5 else 0
        st.caption(f"Is weekend: {'Yes ✅' if is_weekend else 'No'}")

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
        st.subheader("🧪 Pollutant Levels")
        pm25    = st.slider("PM2.5 (µg/m³)",      0.0, 500.0, 60.0, step=0.5)
        pm25_7d = st.slider("PM2.5 7-day Mean",    0.0, 500.0, 55.0, step=0.5,
                            help="7-day rolling mean of PM2.5 for that city")
        no      = st.slider("NO (µg/m³)",           0.0, 200.0, 10.0, step=0.5)
        no2     = st.slider("NO2 (µg/m³)",          0.0, 200.0, 25.0, step=0.5)
        nox     = st.slider("NOx (ppb)",            0.0, 300.0, 30.0, step=0.5)
        co      = st.slider("CO (mg/m³)",           0.0,  50.0,  1.0, step=0.1)
        so2     = st.slider("SO2 (µg/m³)",          0.0, 200.0, 12.0, step=0.5)
        o3      = st.slider("O3 (µg/m³)",           0.0, 200.0, 30.0, step=0.5)
        benzene = st.slider("Benzene (µg/m³)",      0.0,  50.0,  2.0, step=0.1)
        toluene = st.slider("Toluene (µg/m³)",      0.0, 200.0, 10.0, step=0.5)

    with col_right:
        st.subheader("📈 Prediction Result")

        if models is None:
            st.warning("⚠️ Please upload `city_day.csv` in the sidebar to activate predictions.")
        else:
            # Show model source badge
            src = models.get("source", "unknown")
            if src == "pkl":
                st.markdown(
                    "🟢 **Model source:** Loaded from your saved `.pkl` files (notebook-trained)",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "🟡 **Model source:** Retrained from scratch (no `.pkl` files found)",
                    unsafe_allow_html=True,
                )

            le_city = models["le_city"]
            le_aqi  = models["le_aqi"]
            scaler  = models["scaler"]
            rf_reg  = models["rf_reg"]
            rf_clf  = models["rf_clf"]

            city_enc = le_city.transform([city])[0] if city in le_city.classes_ else 0

            input_data = pd.DataFrame([[
                city_enc, pm25, no, no2, nox, co, so2, o3,
                benzene, toluene, year, month, day_of_week, is_weekend, pm25_7d,
            ]], columns=models["X_cols"])

            input_scaled = scaler.transform(input_data)
            aqi_pred = rf_reg.predict(input_scaled)[0]
            cat_enc  = rf_clf.predict(input_scaled)[0]
            category = le_aqi.inverse_transform([cat_enc])[0]
            proba    = rf_clf.predict_proba(input_scaled)[0]

            info  = AQI_INFO.get(category, {"color": "#555", "emoji": "❓", "health": ""})
            color = info["color"]
            emoji = info["emoji"]

            # Big AQI result card
            st.markdown(f"""
            <div style="background:{color}18;border:2px solid {color};border-radius:14px;
                        padding:24px;text-align:center;margin:12px 0">
                <div style="font-size:52px;font-weight:700;color:{color}">{aqi_pred:.0f}</div>
                <div style="font-size:22px;color:{color};margin-top:4px">{emoji} {category}</div>
            </div>
            """, unsafe_allow_html=True)

            st.info(f"💡 **Health Advice:** {info['health']}")

            # Gauge
            fig_gauge = draw_gauge(aqi_pred, category)
            st.pyplot(fig_gauge, use_container_width=True)
            plt.close()

            # Class probabilities
            st.markdown("#### Class Probabilities")
            classes = le_aqi.classes_
            prob_df = pd.DataFrame({"Category": classes, "Probability": proba * 100}) \
                        .sort_values("Probability", ascending=False)
            for _, row in prob_df.iterrows():
                cat_color = AQI_INFO.get(row["Category"], {}).get("color", "#888")
                bar_w = int(row["Probability"])
                st.markdown(f"""
                <div style="margin-bottom:6px">
                  <span style="font-size:13px;width:100px;display:inline-block">{row['Category']}</span>
                  <span style="background:{cat_color};width:{bar_w}%;display:inline-block;
                               height:16px;border-radius:4px;vertical-align:middle"></span>
                  <span style="font-size:12px;margin-left:6px">{row['Probability']:.1f}%</span>
                </div>
                """, unsafe_allow_html=True)

            # AQI scale reference
            st.markdown("#### AQI Scale Reference")
            for cat, (lo, hi) in AQI_RANGES.items():
                cat_color = AQI_INFO.get(cat, {}).get("color", "#888")
                bold = "**" if cat == category else ""
                st.markdown(
                    f"<span style='background:{cat_color};color:white;padding:2px 10px;"
                    f"border-radius:10px;font-size:12px'>{cat}</span> {bold}{lo}–{hi}{bold}",
                    unsafe_allow_html=True,
                )

# ─────────────────────────────────────────────────────────
# PAGE 2 — DATA EXPLORER
# ─────────────────────────────────────────────────────────
elif page == "📊 Data Explorer":
    st.markdown("""
    <div class="header-banner">
        <h2 style="margin:0;color:white">📊 Data Explorer</h2>
        <p style="margin:6px 0 0;color:#d0ede5;font-size:14px">
            Explore air quality trends and pollutant patterns across India (2015–2020).
        </p>
    </div>
    """, unsafe_allow_html=True)

    if models is None:
        st.warning("⚠️ Please upload `city_day.csv` in the sidebar to view charts.")
        st.stop()

    df = models["df"]

    st.subheader("📈 Monthly Average AQI Trend (2015–2020)")
    monthly = df.set_index("Date").resample("ME")["AQI"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(monthly["Date"], monthly["AQI"], color="teal", lw=2, marker="o", ms=3)
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-12-31"),
               alpha=0.12, color="red", label="COVID-19 Lockdown")
    ax.set_xlabel("Date"); ax.set_ylabel("AQI")
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
    st.pyplot(fig, use_container_width=True); plt.close()

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.subheader("🏙️ Top 10 Most Polluted Cities")
        city_aqi = df.groupby("City")["AQI"].mean().sort_values(ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.barh(city_aqi.index[::-1], city_aqi.values[::-1],
                       color="salmon", edgecolor="black", alpha=0.85)
        for bar in bars:
            ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2,
                    f"{bar.get_width():.0f}", va="center", fontsize=9)
        ax.set_xlabel("Average AQI"); plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

        st.subheader("🥧 AQI Category Distribution")
        bucket_counts = df["AQI_Bucket"].value_counts()
        colors_pie = ["#009966","#99CC00","#FFDE33","#FF9933","#CC0033","#660099"]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(bucket_counts.values, labels=bucket_counts.index,
               autopct="%1.1f%%", colors=colors_pie[:len(bucket_counts)], startangle=90)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    with col2:
        st.subheader("🔥 Pollutant Correlation Heatmap")
        pollutants = ["PM2.5","NO","NO2","NOx","CO","SO2","O3","Benzene","Toluene","AQI"]
        corr = df[pollutants].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn",
                    mask=mask, linewidths=0.5, annot_kws={"size": 8}, ax=ax)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    st.subheader("🗓️ Monthly AQI Distribution (Seasonality)")
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.boxplot(data=df, x="Month", y="AQI", palette="coolwarm", ax=ax)
    ax.set_xticks(range(12))
    ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True); plt.close()

    st.subheader("🔍 Explore a Specific City")
    sel_city = st.selectbox("Select city", sorted(df["City"].unique()))
    city_df  = df[df["City"] == sel_city].sort_values("Date")
    fig, ax  = plt.subplots(figsize=(12, 4))
    ax.plot(city_df["Date"], city_df["AQI"], color="steelblue", lw=1.5)
    ax.fill_between(city_df["Date"], city_df["AQI"], alpha=0.15, color="steelblue")
    ax.set_title(f"Daily AQI — {sel_city}", fontweight="bold")
    ax.set_ylabel("AQI"); ax.grid(alpha=0.3); plt.tight_layout()
    st.pyplot(fig, use_container_width=True); plt.close()

    st.markdown(f"**Dataset rows for {sel_city}:** {len(city_df):,}")
    st.dataframe(city_df[["Date","PM2.5","NO2","CO","SO2","AQI","AQI_Bucket"]].tail(10),
                 use_container_width=True)

# ─────────────────────────────────────────────────────────
# PAGE 3 — MODEL INFO
# ─────────────────────────────────────────────────────────
elif page == "🌲 Model Info":
    st.markdown("""
    <div class="header-banner">
        <h2 style="margin:0;color:white">🌲 Model Information</h2>
        <p style="margin:6px 0 0;color:#d0ede5;font-size:14px">
            Random Forest architecture, performance metrics, and feature importance.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if models is None:
        st.warning("⚠️ Please upload `city_day.csv` in the sidebar to view model details.")
        st.stop()

    src = models.get("source", "unknown")
    if src == "pkl":
        st.success("✅ These metrics are from your **notebook-trained model** (loaded via `.pkl` files).")
    else:
        st.info("🟡 These metrics are from a model **retrained here** — not from your notebook.")

    rf_reg     = models["rf_reg"]
    rf_clf     = models["rf_clf"]
    X_test     = models["X_test_s"]
    y_test_reg = models["y_test_reg"]
    y_test_clf = models["y_test_clf"]
    le_aqi     = models["le_aqi"]
    X_cols     = models["X_cols"]

    y_pred_reg = rf_reg.predict(X_test)
    y_pred_clf = rf_clf.predict(X_test)

    r2   = r2_score(y_test_reg, y_pred_reg)
    mae  = mean_absolute_error(y_test_reg, y_pred_reg)
    rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))
    acc  = accuracy_score(y_test_clf, y_pred_clf)
    prec = precision_score(y_test_clf, y_pred_clf, average="weighted")
    rec  = recall_score(y_test_clf, y_pred_clf, average="weighted")
    f1   = f1_score(y_test_clf, y_pred_clf, average="weighted")

    st.subheader("📋 Model Performance")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("**🌲 Regressor (AQI Value)**")
        c1, c2, c3 = st.columns(3)
        c1.metric("R²",   f"{r2:.4f}")
        c2.metric("MAE",  f"{mae:.2f}")
        c3.metric("RMSE", f"{rmse:.2f}")
    with col2:
        st.markdown("**🌲 Classifier (AQI Category)**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy",  f"{acc:.4f}")
        c2.metric("Precision", f"{prec:.4f}")
        c3.metric("Recall",    f"{rec:.4f}")
        c4.metric("F1",        f"{f1:.4f}")

    st.markdown("---")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.subheader("📌 Feature Importance — Regressor")
        fi_reg = pd.DataFrame({"Feature": X_cols, "Importance": rf_reg.feature_importances_}) \
                   .sort_values("Importance", ascending=True).tail(12)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(fi_reg["Feature"], fi_reg["Importance"], color="steelblue", edgecolor="none")
        ax.set_xlabel("Importance Score"); ax.grid(axis="x", alpha=0.3); plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()
    with col2:
        st.subheader("📌 Feature Importance — Classifier")
        fi_clf = pd.DataFrame({"Feature": X_cols, "Importance": rf_clf.feature_importances_}) \
                   .sort_values("Importance", ascending=True).tail(12)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(fi_clf["Feature"], fi_clf["Importance"], color="coral", edgecolor="none")
        ax.set_xlabel("Importance Score"); ax.grid(axis="x", alpha=0.3); plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    st.markdown("---")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.subheader("🎯 Actual vs Predicted AQI")
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(y_test_reg, y_pred_reg, alpha=0.3, s=10, color="royalblue")
        lims = [min(y_test_reg.min(), y_pred_reg.min()),
                max(y_test_reg.max(), y_pred_reg.max())]
        ax.plot(lims, lims, "r--", lw=2, label="Perfect")
        ax.set_xlabel("Actual AQI"); ax.set_ylabel("Predicted AQI")
        ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()
    with col2:
        st.subheader("🟦 Confusion Matrix")
        cm     = confusion_matrix(y_test_clf, y_pred_clf)
        labels = [str(c) for c in le_aqi.classes_]
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels, ax=ax,
                    linewidths=0.5, linecolor="white")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        plt.xticks(rotation=30, ha="right"); plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    st.markdown("---")
    st.subheader("⚙️ Model Hyperparameters")
    c1, c2 = st.columns(2)
    with c1:
        st.json({"model": "RandomForestRegressor", "n_estimators": 200,
                 "max_depth": 20, "min_samples_split": 5,
                 "min_samples_leaf": 2, "random_state": 42})
    with c2:
        st.json({"model": "RandomForestClassifier", "n_estimators": 200,
                 "max_depth": 20, "min_samples_split": 5,
                 "min_samples_leaf": 2, "class_weight": "balanced", "random_state": 42})

    st.markdown("---")
    st.markdown("""
    **About this project**  
    Built for ITC AMS Group 01 — Air Quality Prediction Mini Project.  
    Dataset: [Kaggle India Air Quality Data (2015–2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india).  
    Supervised by **Dr. Phauk Sokkhey**.
    """)