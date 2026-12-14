from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import streamlit as st
from scipy import stats

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from statsmodels.stats.outliers_influence import variance_inflation_factor

st.set_page_config(
    page_title="California Housing — EDA & Model",
    page_icon="🏠",
    layout="wide",
)
st.markdown(
    """
    <style>
    /* Latar belakang utama dengan gradasi biru gelap (navy) */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(160deg, #070D1C 0%, #0D1833 50%, #132347 100%);
    }

    /* Sidebar dengan gradasi midnight navy */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #091022 0%, #101D3D 100%);
        border-right: 1px solid rgba(59, 130, 246, 0.28);
    }

    /* Kartu st.metric dengan border biru navy terang agar panah hijau/merah kontras */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(30, 58, 138, 0.35), rgba(15, 23, 42, 0.65));
        border: 1px solid rgba(96, 165, 250, 0.35);
        border-radius: 12px;
        padding: 14px 16px;
    }

    /* Tombol utama dengan gradasi navy ke royal blue */
    .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
        background: linear-gradient(90deg, #1E3A8A 0%, #2563EB 55%, #3B82F6 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {
        background: linear-gradient(90deg, #2563EB 0%, #3B82F6 100%);
        color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================
# 1. PEMUATAN DATA & PERHITUNGAN EDA 10 MASALAH KRITIS (CACHED)
# =============================================================
@st.cache_data
def load_housing() -> pd.DataFrame:
    candidates = [Path("housing.csv"), Path("trtr/housing.csv")]
    csv_path = next((p for p in candidates if p.exists()), None)
    if csv_path is None:
        raise FileNotFoundError(
            "File 'housing.csv' tidak ditemukan di root folder maupun 'trtr/housing.csv'."
        )
    df = pd.read_csv(csv_path)
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]
    return df


@st.cache_data
def compute_eda_diagnostics(df: pd.DataFrame) -> dict:
    raw_num_cols = [
        "longitude",
        "latitude",
        "housing_median_age",
        "total_rooms",
        "total_bedrooms",
        "population",
        "households",
        "median_income",
        "median_house_value",
    ]
    raw_df = df[raw_num_cols + ["ocean_proximity"]]

    # Pemeriksaan kualitas data mentah
    missing_total = int(raw_df.isnull().sum().sum())
    missing_bedrooms = int(df["total_bedrooms"].isnull().sum())
    dup_total = int(raw_df.duplicated().sum())
    anomali_fisik = int(
        (
            (df["housing_median_age"] <= 0)
            | (df["total_rooms"] <= 0)
            | (df["population"] <= 0)
            | (df["households"] <= 0)
            | (df["median_income"] <= 0)
            | (df["median_house_value"] <= 0)
        ).sum()
    )
    zero_pct = float((df[raw_num_cols] == 0).sum().sum() / df[raw_num_cols].size * 100)

    # Baris mengandung outlier (IQR) pada 9 fitur numerik mentah
    outlier_any = pd.Series(False, index=df.index)
    for col in raw_num_cols:
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        outlier_any |= (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
    rows_with_outlier = int(outlier_any.sum())

    skew_series = df[raw_num_cols].skew()
    skewed_count = int((skew_series.abs() > 0.75).sum())

    n_cap_price = int((df["median_house_value"] == 500001).sum())
    n_cap_age = int((df["housing_median_age"] == 52).sum())

    # 10 Masalah Kritis EDA (sesuai EDA_2.py)
    X = df.drop(columns=["median_house_value"])
    y = df["median_house_value"]
    X_num = X.select_dtypes(include=[np.number])

    # 1. Data Leakage
    scaler_bocor = StandardScaler()
    X_bocor = scaler_bocor.fit_transform(X_num.fillna(X_num.median()))
    X_tr_l, X_ts_l, y_tr_l, y_ts_l = train_test_split(X_bocor, y, test_size=0.2, random_state=42)
    rmse_bocor = float(
        np.sqrt(mean_squared_error(y_ts_l, LinearRegression().fit(X_tr_l, y_tr_l).predict(X_ts_l)))
    )

    X_tr, X_ts, y_tr, y_ts = train_test_split(X_num, y, test_size=0.2, random_state=42)
    pipe_benar = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ]).fit(X_tr, y_tr)
    rmse_benar = float(np.sqrt(mean_squared_error(y_ts, pipe_benar.predict(X_ts))))

    # 2. Skewness ekstrem pada population
    pop_raw = df["population"].dropna()
    skew_awal = float(pop_raw.skew())
    pop_std = StandardScaler().fit_transform(pop_raw.to_frame()).flatten()
    skew_std = float(pd.Series(pop_std).skew())
    pop_log_rob = RobustScaler().fit_transform(np.log1p(pop_raw).to_frame()).flatten()
    skew_rob = float(pd.Series(pop_log_rob).skew())

    # 3. Listwise deletion vs Imputasi
    df_dropped = df.dropna()
    mean_awal = float(y.mean())
    mean_dropped = float(df_dropped["median_house_value"].mean())

    # 4. Multikolinearitas tinggi (VIF)
    fitur_vif = ["total_rooms", "total_bedrooms", "population", "households"]
    X_vif_raw = df[fitur_vif].dropna()
    vif_before = {
        fitur_vif[i]: float(variance_inflation_factor(X_vif_raw.values, i))
        for i in range(len(fitur_vif))
    }
    fitur_baru = ["rooms_per_household", "bedrooms_per_room", "population_per_household"]
    X_vif_new = df[fitur_baru].dropna()
    vif_after = {
        fitur_baru[i]: float(variance_inflation_factor(X_vif_new.values, i))
        for i in range(len(fitur_baru))
    }

    # 5. Paradoks akurasi (imbalance > $400,000)
    df_clf = df.dropna().copy()
    y_biner = (df_clf["median_house_value"] > 400000).astype(int)
    X_clf = df_clf[["median_income", "housing_median_age"]]
    pred_dummy = np.zeros(len(y_biner))
    acc_dummy = float(accuracy_score(y_biner, pred_dummy))
    f1_dummy = float(f1_score(y_biner, pred_dummy, average="macro", zero_division=0))

    model_bal = LogisticRegression(class_weight="balanced").fit(X_clf, y_biner)
    pred_bal = model_bal.predict(X_clf)
    acc_bal = float(accuracy_score(y_biner, pred_bal))
    f1_bal = float(f1_score(y_biner, pred_bal, average="macro"))

    # 6. Bias linearitas (Pearson vs Mutual Information)
    X_lin = df[["longitude", "latitude", "median_income"]].dropna()
    y_lin = df.loc[X_lin.index, "median_house_value"]
    pearson_lon = float(abs(stats.pearsonr(X_lin["longitude"], y_lin)[0]))
    mi_scores = mutual_info_regression(X_lin, y_lin, random_state=42)
    mi_lon = float(mi_scores[0])

    # 7. High-cardinality synthetic ID
    df_id = df.dropna().copy()
    df_id["synthetic_id"] = np.arange(len(df_id))
    tree_id = DecisionTreeRegressor(random_state=42).fit(
        df_id[["synthetic_id", "median_income"]], df_id["median_house_value"]
    )
    imp_id = float(tree_id.feature_importances_[0] * 100)
    imp_inc = float(tree_id.feature_importances_[1] * 100)

    # 8. Masking effect outlier (Z-Score vs Modified Z-Score MAD)
    med_inc = df["median_income"].dropna()
    outliers_z = int((np.abs(stats.zscore(med_inc)) > 3).sum())
    med_val = np.median(med_inc)
    mad_val = np.median(np.abs(med_inc - med_val))
    mod_z = 0.6745 * np.abs(med_inc - med_val) / mad_val
    outliers_mad = int((mod_z > 3.5).sum())

    # 9. Multimodalitas (Mean global vs per ocean_proximity)
    mean_global = float(df["median_house_value"].mean())
    mean_per_grup = df.groupby("ocean_proximity")["median_house_value"].mean().to_dict()

    # 10. Outlier valid & transformasi Yeo-Johnson
    q1, q3 = df["median_income"].quantile(0.25), df["median_income"].quantile(0.75)
    upper_b = q3 + 1.5 * (q3 - q1)
    hilang_count = int((df["median_income"] > upper_b).sum())
    inc_yj = stats.yeojohnson(df["median_income"])[0]
    skew_inc_raw = float(df["median_income"].skew())
    skew_inc_yj = float(pd.Series(inc_yj).skew())

    return {
        "raw_num_cols": raw_num_cols,
        "missing_total": missing_total,
        "missing_bedrooms": missing_bedrooms,
        "dup_total": dup_total,
        "anomali_fisik": anomali_fisik,
        "zero_pct": zero_pct,
        "rows_with_outlier": rows_with_outlier,
        "skewed_count": skewed_count,
        "n_cap_price": n_cap_price,
        "n_cap_age": n_cap_age,
        "p1": {"rmse_bocor": rmse_bocor, "rmse_benar": rmse_benar},
        "p2": {
            "skew_awal": skew_awal,
            "skew_std": skew_std,
            "skew_rob": skew_rob,
            "pop_std": pop_std,
            "pop_log_rob": pop_log_rob,
        },
        "p3": {
            "n_awal": len(df),
            "n_drop": len(df_dropped),
            "mean_awal": mean_awal,
            "mean_drop": mean_dropped,
        },
        "p4": {"vif_before": vif_before, "vif_after": vif_after},
        "p5": {
            "acc_dummy": acc_dummy,
            "f1_dummy": f1_dummy,
            "acc_bal": acc_bal,
            "f1_bal": f1_bal,
        },
        "p6": {"pearson_lon": pearson_lon, "mi_lon": mi_lon},
        "p7": {"imp_id": imp_id, "imp_inc": imp_inc},
        "p8": {"outliers_z": outliers_z, "outliers_mad": outliers_mad},
        "p9": {"mean_global": mean_global, "mean_per_grup": mean_per_grup},
        "p10": {
            "hilang_count": hilang_count,
            "skew_inc_raw": skew_inc_raw,
            "skew_inc_yj": skew_inc_yj,
            "inc_raw": df["median_income"].to_numpy(),
            "inc_yj": inc_yj,
        },
    }


@st.cache_resource
def fit_models(df: pd.DataFrame, n_estimators: int = 200, max_depth=None, min_samples_split: int = 2):
    X = df.drop(columns=["median_house_value"])
    y = df["median_house_value"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    num_attribs = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_attribs = ["ocean_proximity"]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("num", num_pipe, num_attribs),
        ("cat", cat_pipe, cat_attribs),
    ])

    lin_pipe = Pipeline([("prep", prep), ("model", LinearRegression())])
    rf_pipe = Pipeline([
        ("prep", prep),
        ("model", RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    lin_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    pred_lin = lin_pipe.predict(X_test)
    pred_rf = rf_pipe.predict(X_test)

    def metrics(y_true, y_pred):
        return {
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": float(r2_score(y_true, y_pred)),
            "MAPE": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
        }

    return {
        "y_test": y_test,
        "pred_lin": pred_lin,
        "pred_rf": pred_rf,
        "metrics_lin": metrics(y_test, pred_lin),
        "metrics_rf": metrics(y_test, pred_rf),
        "rf_model": rf_pipe,
    }


try:
    df_main = load_housing()
    eda_stats = compute_eda_diagnostics(df_main)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()


# =============================================================
# HALAMAN 1: BERANDA
# =============================================================
def page_beranda():
    st.title("🏠 Beranda — Analisis & Prediksi California Housing")
    st.write(
        "Aplikasi web interaktif berbasis **California Housing Dataset** (`20.640` blok sensus) "
        "yang mencakup audit kualitas data, diagnosis 10 masalah kritis EDA (*sebelum vs sesudah*), "
        "reduksi dimensi PCA, optimasi *Random Forest Regressor*, hingga prediksi harga rumah."
    )

    res = fit_models(df_main, n_estimators=200, max_depth=None, min_samples_split=2)
    m_rf = res["metrics_rf"]
    m_lin = res["metrics_lin"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Blok Sensus", f"{len(df_main):,}", "10 kolom asli + 3 fitur rasio")
    c2.metric("Median Harga Rumah", f"${df_main['median_house_value'].median():,.0f}")
    c3.metric(
        "RMSE Random Forest (Terbaik)",
        f"${m_rf['RMSE']:,.2f}",
        f"-${m_lin['RMSE'] - m_rf['RMSE']:,.2f} vs Linear",
        delta_color="normal",
    )
    c4.metric("R² Score Test Set", f"{m_rf['R2']:.4f}", f"MAE: ${m_rf['MAE']:,.2f}")


# =============================================================
# HALAMAN 2: TENTANG DATASET
# =============================================================
def page_tentang_dataset():
    st.title("🗄️ Tentang Dataset")
    st.write(
        "Dataset **California Housing** berisi statistik blok sensus di California dengan variabel target "
        "`median_house_value` (dalam USD). Dataset ini memiliki 9 fitur numerik asli dan 1 fitur kategorikal "
        "(`ocean_proximity`)."
    )
    st.dataframe(df_main.head(15), use_container_width=True)

    kamus = pd.DataFrame([
        {"Fitur": "longitude & latitude", "Tipe": "Numerik", "Deskripsi": "Koordinat geografis blok sensus"},
        {"Fitur": "housing_median_age", "Tipe": "Numerik", "Deskripsi": "Median umur bangunan rumah (ter-cap di 52 tahun)"},
        {"Fitur": "total_rooms", "Tipe": "Numerik", "Deskripsi": "Jumlah total seluruh ruangan dalam satu blok"},
        {"Fitur": "total_bedrooms", "Tipe": "Numerik", "Deskripsi": "Jumlah total kamar tidur (memiliki 207 nilai kosong)"},
        {"Fitur": "population", "Tipe": "Numerik", "Deskripsi": "Jumlah penduduk dalam satu blok sensus"},
        {"Fitur": "households", "Tipe": "Numerik", "Deskripsi": "Jumlah kepala keluarga / rumah tangga dalam blok"},
        {"Fitur": "median_income", "Tipe": "Numerik", "Deskripsi": "Median pendapatan rumah tangga (puluhan ribu USD)"},
        {"Fitur": "ocean_proximity", "Tipe": "Kategorikal", "Deskripsi": "Kedekatan blok terhadap laut (<1H OCEAN, INLAND, dll.)"},
        {"Fitur": "median_house_value", "Tipe": "Target (USD)", "Deskripsi": "Median harga rumah di blok (ter-cap di $500,001)"},
    ])
    st.markdown("#### Kamus Variabel")
    st.dataframe(kamus, use_container_width=True, hide_index=True)


# =============================================================
# HALAMAN 3: EKSPLORASI DATA (EDA) — SESUAI STRUKTUR CONTOH
# =============================================================
def page_eda():
    st.title("📊 Eksplorasi Data (EDA)")

    # --- Bagian A: Pemeriksaan kualitas data mentah ---
    st.header("Pemeriksaan kualitas data mentah")

    col_clean, col_warn = st.columns(2)

    with col_clean:
        st.subheader("Pemeriksaan bersih")
        m1, m2 = st.columns(2)
        m1.metric("Data kosong (missing)", f"{eda_stats['missing_total']:,}")
        m2.metric("Baris duplikat", f"{eda_stats['dup_total']:,}")

        m3, m4 = st.columns(2)
        m3.metric("Anomali fisik", f"{eda_stats['anomali_fisik']:,}")
        m4.metric("Nilai nol", f"{eda_stats['zero_pct']:.2f}%")

        st.caption(
            f"Seluruh {eda_stats['missing_total']} data kosong hanya berada pada kolom `total_bedrooms` "
            f"(1,00% dari 20.640 baris), sedangkan fitur lain 100% lengkap tanpa nilai negatif atau nol."
        )

    with col_warn:
        st.subheader("Temuan yang perlu diperhatikan")
        w1, w2 = st.columns(2)
        w1.metric("Baris mengandung outlier (IQR)", f"{eda_stats['rows_with_outlier']:,}")
        w2.metric("Fitur sangat miring", f"{eda_stats['skewed_count']} dari 9")

        w3, w4 = st.columns(2)
        w3.metric("Capped harga ($500,001)", f"{eda_stats['n_cap_price']:,} (4,68%)")
        w4.metric("Capped umur (52 thn)", f"{eda_stats['n_cap_age']:,} (6,17%)")

        st.caption(
            "Nilai ter-cap pada batas atas (`$500,001` dan `52` tahun) berasal dari pembatasan sensus, "
            "bukan kesalahan input."
        )

    st.divider()

    # --- Bagian B: Jelajah fitur ---
    st.header("Jelajah fitur")
    tab_dist, tab_corr = st.tabs(["Distribusi per kategori ocean_proximity", "Korelasi antar fitur"])

    with tab_dist:
        fitur_pilihan = st.selectbox(
            "Pilih fitur",
            options=eda_stats["raw_num_cols"] + ["rooms_per_household", "bedrooms_per_room", "population_per_household"],
            index=7,  # default: median_income
        )
        skew_val = float(df_main[fitur_pilihan].dropna().skew())
        st.metric(f"Skewness {fitur_pilihan}", f"{skew_val:.3f}")

        g1, g2 = st.columns(2)
        with g1:
            fig_h, ax_h = plt.subplots(figsize=(6, 3.8))
            ax_h.hist(df_main[fitur_pilihan].dropna(), bins=45, color="#2E74B5", edgecolor="white")
            ax_h.set_title(f"Distribusi {fitur_pilihan}")
            ax_h.set_xlabel(fitur_pilihan)
            ax_h.set_ylabel("Jumlah Blok Sensus")
            ax_h.grid(axis="y", linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig_h)
            plt.close(fig_h)

        with g2:
            fig_b, ax_b = plt.subplots(figsize=(6, 3.8))
            sns.boxplot(
                data=df_main,
                x="ocean_proximity",
                y=fitur_pilihan,
                ax=ax_b,
                palette="Blues",
            )
            ax_b.set_title(f"{fitur_pilihan} per Ocean Proximity")
            ax_b.set_xlabel("")
            plt.xticks(rotation=15)
            ax_b.grid(axis="y", linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig_b)
            plt.close(fig_b)

    with tab_corr:
        num_corr = df_main[eda_stats["raw_num_cols"]].corr(method="pearson")
        fig_c, ax_c = plt.subplots(figsize=(9.5, 5.2))
        sns.heatmap(num_corr, annot=True, fmt=".2f", cmap="Blues", vmin=-1, vmax=1, ax=ax_c)
        ax_c.set_title("Matriks Korelasi (Pearson) Antar Fitur Numerik")
        plt.tight_layout()
        st.pyplot(fig_c)
        plt.close(fig_c)

    st.divider()

    # --- Bagian C: 10 masalah kritis EDA ---
    st.header("10 masalah kritis EDA")
    st.write(
        "Setiap masalah didiagnosis, dimitigasi, lalu dibuktikan dengan perbandingan **sebelum vs sesudah**. "
        "Angka dihitung langsung dari data `housing.csv`."
    )

    tab_m14, tab_m57, tab_m810 = st.tabs([
        "Masalah 1-4: Kualitas data & preprocessing",
        "Masalah 5-7: Metrik, korelasi, identitas",
        "Masalah 8-10: Outlier & subpopulasi",
    ])

    # ---------------- TAB MASALAH 1-4 ----------------
    with tab_m14:
        # Masalah 1
        st.subheader("1. Kebocoran data (data leakage)")
        c1a, c1b = st.columns(2)
        with c1a:
            st.error(
                f"**SEBELUM**\n\n"
                f"Imputasi dan `StandardScaler` di-fit sebelum *train-test split*, sehingga statistik data uji ikut masuk.\n\n"
                f"**RMSE uji: ${eda_stats['p1']['rmse_bocor']:,.2f}** (preprocessing bocor)."
            )
        with c1b:
            st.success(
                f"**SESUDAH**\n\n"
                f"Semua langkah dibungkus `Pipeline`, *imputer* & *scaler* hanya di-fit pada data latih.\n\n"
                f"**RMSE uji: ${eda_stats['p1']['rmse_benar']:,.2f}**. Isolasi menjaga validitas evaluasi."
            )

        # Masalah 2
        st.subheader("2. Skewness ekstrem pada `population`")
        c2a, c2b = st.columns(2)
        with c2a:
            st.error(
                f"**SEBELUM**\n\n"
                f"`StandardScaler` tidak mengubah bentuk sebaran.\n\n"
                f"**Skewness setelah StandardScaler: {eda_stats['p2']['skew_std']:.3f}** "
                f"(asli **{eda_stats['p2']['skew_awal']:.3f}**)."
            )
        with c2b:
            st.success(
                f"**SESUDAH**\n\n"
                f"Transformasi `log1p` + `RobustScaler` memampatkan ekor kanan.\n\n"
                f"**Skewness turun ke {eda_stats['p2']['skew_rob']:.3f}**."
            )

        fig_p2, ax_p2 = plt.subplots(1, 2, figsize=(10, 3.2))
        ax_p2[0].hist(eda_stats["p2"]["pop_std"], bins=50, color="#e74c3c", edgecolor="white")
        ax_p2[0].set_title(f"Sebelum: StandardScaler (Skew = {eda_stats['p2']['skew_std']:.2f})")
        ax_p2[1].hist(eda_stats["p2"]["pop_log_rob"], bins=50, color="#2ecc71", edgecolor="white")
        ax_p2[1].set_title(f"Sesudah: log1p + RobustScaler (Skew = {eda_stats['p2']['skew_rob']:.2f})")
        plt.tight_layout()
        st.pyplot(fig_p2)
        plt.close(fig_p2)

        # Masalah 3
        st.subheader("3. Listwise deletion (`dropna`)")
        c3a, c3b = st.columns(2)
        with c3a:
            st.error(
                f"**SEBELUM**\n\n"
                f"`dropna()` pada `total_bedrooms` menghapus 207 blok sensus. Data tersisa **{eda_stats['p3']['n_drop']:,}** baris, "
                f"rata-rata harga bergeser ke **${eda_stats['p3']['mean_drop']:,.2f}**."
            )
        with c3b:
            st.success(
                f"**SESUDAH**\n\n"
                f"`SimpleImputer(strategy='median')` / `KNNImputer`: seluruh **{eda_stats['p3']['n_awal']:,}** baris (100%) terjaga "
                f"dengan rata-rata target tetap **${eda_stats['p3']['mean_awal']:,.2f}**."
            )

        # Masalah 4
        st.subheader("4. Multikolinearitas tinggi (VIF)")
        vb = eda_stats["p4"]["vif_before"]
        va = eda_stats["p4"]["vif_after"]
        c4a, c4b = st.columns(2)
        with c4a:
            st.error(
                "**SEBELUM**\n\n"
                "Fitur ukuran blok berkorelasi hampir sempurna.\n\n"
                f"**VIF:** `households` **{vb['households']:.2f}**; `total_bedrooms` **{vb['total_bedrooms']:.2f}**; "
                f"`total_rooms` **{vb['total_rooms']:.2f}**; `population` **{vb['population']:.2f}**."
            )
        with c4b:
            st.success(
                "**SESUDAH**\n\n"
                "Setelah diubah menjadi rasio kepadatan rumah tangga (`rooms_per_household`, `bedrooms_per_room`, `population_per_household`), "
                f"**VIF turun drastis menjadi {va['rooms_per_household']:.2f}, {va['bedrooms_per_room']:.2f}, dan {va['population_per_household']:.2f}**."
            )

        fig_p4, ax_p4 = plt.subplots(1, 2, figsize=(10, 3.2))
        ax_p4[0].barh(list(vb.keys()), list(vb.values()), color="#e74c3c")
        ax_p4[0].axvline(10, color="black", linestyle="--", label="Batas VIF = 10")
        ax_p4[0].set_title("Sebelum: VIF Fitur Mentah")
        ax_p4[0].legend()

        ax_p4[1].barh(list(va.keys()), list(va.values()), color="#2ecc71")
        ax_p4[1].axvline(10, color="black", linestyle="--", label="Batas VIF = 10")
        ax_p4[1].set_xlim(0, 12)
        ax_p4[1].set_title("Sesudah: VIF Fitur Rasio")
        ax_p4[1].legend()
        plt.tight_layout()
        st.pyplot(fig_p4)
        plt.close(fig_p4)

    # ---------------- TAB MASALAH 5-7 ----------------
    with tab_m57:
        # Masalah 5
        st.subheader("5. Paradoks akurasi (imbalance harga > $400.000)")
        c5a, c5b = st.columns(2)
        with c5a:
            st.error(
                f"**SEBELUM**\n\n"
                f"Model dummy menebak seluruh rumah bukan kategori mewah (`> $400k`).\n\n"
                f"**Akurasi: {eda_stats['p5']['acc_dummy']:.4f}**, tetapi **Macro F1-Score hanya {eda_stats['p5']['f1_dummy']:.4f}** (gagal deteksi kelas minoritas)."
            )
        with c5b:
            st.success(
                f"**SESUDAH**\n\n"
                f"`LogisticRegression(class_weight='balanced')` menyeimbangkan bobot kelas.\n\n"
                f"**Macro F1-Score meningkat menjadi {eda_stats['p5']['f1_bal']:.4f}**."
            )

        # Masalah 6
        st.subheader("6. Bias asumsi linearitas (Pearson vs Mutual Information)")
        c6a, c6b = st.columns(2)
        with c6a:
            st.error(
                f"**SEBELUM**\n\n"
                f"Korelasi Pearson pada `longitude` terhadap harga hanya **{eda_stats['p6']['pearson_lon']:.4f}** "
                f"(seolah-olah koordinat tidak berpengaruh)."
            )
        with c6b:
            st.success(
                f"**SESUDAH**\n\n"
                f"`mutual_info_regression` menangkap pola geografis non-linear dengan skor **{eda_stats['p6']['mi_lon']:.4f}** "
                f"(sejajar dengan `median_income`)."
            )

        fig_p6, ax_p6 = plt.subplots(figsize=(6.5, 3))
        ax_p6.bar(
            ["Pearson |r| (Linear)", "Mutual Information (Non-Linear)"],
            [eda_stats["p6"]["pearson_lon"], eda_stats["p6"]["mi_lon"]],
            color=["#e74c3c", "#2ecc71"],
            width=0.45,
        )
        ax_p6.set_title("Perbandingan Skor Relasi `longitude` vs Harga Rumah")
        plt.tight_layout()
        st.pyplot(fig_p6)
        plt.close(fig_p6)

        # Masalah 7
        st.subheader("7. Identitas unik (`synthetic_id`) menyebabkan overfitting")
        c7a, c7b = st.columns(2)
        with c7a:
            st.error(
                f"**SEBELUM**\n\n"
                f"Ketika kolom nomor urut `synthetic_id` dimasukkan ke `DecisionTreeRegressor`, "
                f"model menyerap **{eda_stats['p7']['imp_id']:.2f}%** *feature importance* dari nomor urut."
            )
        with c7b:
            st.success(
                "**SESUDAH**\n\n"
                "Menghapus kolom identitas unik memaksa pohon keputusan belajar **100%** dari fitur substantif (`median_income`)."
            )

    # ---------------- TAB MASALAH 8-10 ----------------
    with tab_m810:
        # Masalah 8
        st.subheader("8. Masking effect outlier pada `median_income`")
        c8a, c8b = st.columns(2)
        with c8a:
            st.error(
                f"**SEBELUM**\n\n"
                f"Z-Score klasik (`|Z| > 3`) hanya mendeteksi **{eda_stats['p8']['outliers_z']}** outlier karena mean dan std ikut tertarik ekstrem atas."
            )
        with c8b:
            st.success(
                f"**SESUDAH**\n\n"
                f"Modified Z-Score berbasis MAD (`|M| > 3.5`) lebih kebal terhadap *masking* dan mendeteksi **{eda_stats['p8']['outliers_mad']}** outlier."
            )

        # Masalah 9
        st.subheader("9. Pengabaian multimodalitas (subpopulasi `ocean_proximity`)")
        grp = eda_stats["p9"]["mean_per_grup"]
        c9a, c9b = st.columns(2)
        with c9a:
            st.error(
                f"**SEBELUM**\n\n"
                f"Satu rata-rata global (**${eda_stats['p9']['mean_global']:,.0f}**) menyamarkan perbedaan lokasi geografis."
            )
        with c9b:
            st.success(
                f"**SESUDAH**\n\n"
                f"Agregasi per segmen menunjukkan kontras tajam: `INLAND` **${grp.get('INLAND', 0):,.0f}** vs "
                f"`NEAR BAY` **${grp.get('NEAR BAY', 0):,.0f}** vs `ISLAND` **${grp.get('ISLAND', 0):,.0f}**."
            )

        fig_p9, ax_p9 = plt.subplots(figsize=(7, 3.2))
        s_grp = pd.Series(grp).sort_values()
        s_grp.plot(kind="barh", color="#2E74B5", ax=ax_p9)
        ax_p9.axvline(eda_stats["p9"]["mean_global"], color="#e74c3c", linestyle="--", label="Mean Global")
        ax_p9.set_title("Rata-rata Harga Rumah per Kategori `ocean_proximity`")
        ax_p9.set_xlabel("Rata-rata Median House Value (USD)")
        ax_p9.legend()
        plt.tight_layout()
        st.pyplot(fig_p9)
        plt.close(fig_p9)

        # Masalah 10
        st.subheader("10. Menghapus outlier valid vs transformasi Yeo-Johnson")
        c10a, c10b = st.columns(2)
        with c10a:
            st.error(
                f"**SEBELUM**\n\n"
                f"Membuang baris di atas batas atas IQR `median_income` menghilangkan **{eda_stats['p10']['hilang_count']}** blok sensus berpendapatan tinggi "
                f"(yang justru berkorelasi dengan harga puncak `$500k`)."
            )
        with c10b:
            st.success(
                f"**SESUDAH**\n\n"
                f"Transformasi `Yeo-Johnson` menstabilkan distribusi tanpa membuang satu pun baris: "
                f"skewness turun dari **{eda_stats['p10']['skew_inc_raw']:.3f}** menjadi **{eda_stats['p10']['skew_inc_yj']:.3f}**."
            )

        fig_p10, ax_p10 = plt.subplots(1, 2, figsize=(10, 3.2))
        ax_p10[0].hist(eda_stats["p10"]["inc_raw"], bins=45, color="#e74c3c", edgecolor="white")
        ax_p10[0].set_title(f"Sebelum: Raw median_income (Skew = {eda_stats['p10']['skew_inc_raw']:.2f})")
        ax_p10[1].hist(eda_stats["p10"]["inc_yj"], bins=45, color="#2ecc71", edgecolor="white")
        ax_p10[1].set_title(f"Sesudah: Yeo-Johnson (Skew = {eda_stats['p10']['skew_inc_yj']:.3f})")
        plt.tight_layout()
        st.pyplot(fig_p10)
        plt.close(fig_p10)


# =============================================================
# HALAMAN 4: PREPROCESSING
# =============================================================
def page_preprocessing():
    st.title("🎛️ Preprocessing & Pipeline")
    st.write(
        "Alur pra-pemrosesan mengikuti desain `ColumnTransformer` untuk memisahkan fitur numerik dan kategorikal "
        "secara aman tanpa *data leakage*:"
    )
    st.markdown(
        "1. **Feature Engineering:** Membuat `rooms_per_household`, `bedrooms_per_room`, dan `population_per_household`.\n"
        "2. **Train-Test Split (80/20, `random_state=42`):** Dilakukan sebelum imputasi dan *scaling*.\n"
        "3. **Pipeline Numerik:** `SimpleImputer(strategy='median')` + `StandardScaler()`.\n"
        "4. **Pipeline Kategorikal (`ocean_proximity`):** `SimpleImputer(strategy='most_frequent')` + `OneHotEncoder(handle_unknown='ignore')`."
    )
    st.dataframe(
        df_main[["rooms_per_household", "bedrooms_per_room", "population_per_household"]]
        .describe()
        .T.style.format("{:,.3f}"),
        use_container_width=True,
    )


# =============================================================
# HALAMAN 5: REDUKSI DIMENSI (PCA)
# =============================================================
def page_pca():
    st.title("🧬 Reduksi Dimensi (PCA)")
    feats = [
        "longitude",
        "latitude",
        "housing_median_age",
        "total_rooms",
        "total_bedrooms",
        "population",
        "households",
        "median_income",
    ]
    df_p = df_main[feats].copy()
    df_p["total_bedrooms"] = df_p["total_bedrooms"].fillna(df_p["total_bedrooms"].median())
    X_sc = StandardScaler().fit_transform(df_p)
    pca = PCA().fit(X_sc)
    cum_var = np.cumsum(pca.explained_variance_ratio_)

    summary = pd.DataFrame({
        "Komponen": [f"PC{i+1}" for i in range(len(cum_var))],
        "Explained Variance Ratio": pca.explained_variance_ratio_,
        "Cumulative Variance": cum_var,
    })
    st.dataframe(
        summary.style.format({"Explained Variance Ratio": "{:.4f}", "Cumulative Variance": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
    )

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(range(1, len(cum_var) + 1), cum_var, marker="o", linestyle="--", color="#2E74B5")
    ax.axhline(0.90, color="#e74c3c", linestyle="-", label="Ambang 90% Variansi")
    ax.set_xlabel("Jumlah Komponen")
    ax.set_ylabel("Variansi Kumulatif")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# =============================================================
# HALAMAN 6: TEKNIK OPTIMASI
# =============================================================
def page_optimasi():
    st.title("🪄 Teknik Optimasi Model (Laporan Kelompok 1)")
    st.write(
        "Berdasarkan hasil `GridSearchCV` (3-Fold CV, metrik `neg_mean_squared_error`) pada laporan optimasi model, "
        "kombinasi parameter terbaik adalah **`n_estimators = 200`**, **`max_depth = None`**, dan **`min_samples_split = 2`**."
    )

    opt_table = pd.DataFrame([
        {"Parameter / Metrik": "n_estimators terbaik", "Nilai": "200"},
        {"Parameter / Metrik": "max_depth terbaik", "Nilai": "None (tidak dibatasi)"},
        {"Parameter / Metrik": "min_samples_split terbaik", "Nilai": "2"},
        {"Parameter / Metrik": "RMSE pada Test Set (GridSearch)", "Nilai": "$49,499.52"},
    ])
    st.dataframe(opt_table, use_container_width=True, hide_index=True)

    st.markdown("#### Uji Interaktif Hyperparameter Random Forest")
    c1, c2 = st.columns(2)
    n_est = c1.select_slider("n_estimators", options=[50, 100, 200], value=200)
    depth_label = c2.select_slider("max_depth", options=["None", "10", "15", "20"], value="None")
    max_d = None if depth_label == "None" else int(depth_label)

    res = fit_models(df_main, n_estimators=n_est, max_depth=max_d, min_samples_split=2)
    st.metric(
        "RMSE Test Set",
        f"${res['metrics_rf']['RMSE']:,.2f}",
        f"-${res['metrics_lin']['RMSE'] - res['metrics_rf']['RMSE']:,.2f} dibanding Linear Regression",
    )


# =============================================================
# HALAMAN 7: MODELLING & EVALUASI
# =============================================================
def page_evaluasi():
    st.title("📈 Modelling & Evaluasi")
    res = fit_models(df_main, n_estimators=200, max_depth=None, min_samples_split=2)
    m_lin = res["metrics_lin"]
    m_rf = res["metrics_rf"]

    df_eval = pd.DataFrame([
        {"Model": "Linear Regression (Baseline)", **m_lin},
        {"Model": "Random Forest (n=200, depth=None)", **m_rf},
    ])
    st.dataframe(
        df_eval.style.format({
            "MAE": "${:,.2f}",
            "RMSE": "${:,.2f}",
            "R2": "{:.4f}",
            "MAPE": "{:.2f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    axes[0].bar(
        ["Linear Regression", "Random Forest"],
        [m_lin["RMSE"], m_rf["RMSE"]],
        color=["#e74c3c", "#2ecc71"],
        width=0.45,
    )
    axes[0].set_title("Perbandingan Tingkat Error (RMSE)")
    axes[0].set_ylabel("RMSE (USD)")

    y_t = res["y_test"]
    axes[1].scatter(y_t, res["pred_lin"], alpha=0.2, s=10, color="#e74c3c", label="Linear Regression")
    axes[1].scatter(y_t, res["pred_rf"], alpha=0.2, s=10, color="#2ecc71", label="Random Forest")
    axes[1].plot([y_t.min(), y_t.max()], [y_t.min(), y_t.max()], "k--", lw=1.5, label="Garis Ideal")
    axes[1].set_title("Harga Asli vs Hasil Prediksi")
    axes[1].set_xlabel("Harga Asli (USD)")
    axes[1].set_ylabel("Harga Prediksi (USD)")
    axes[1].legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# =============================================================
# HALAMAN 8: PREDIKSI SATU BLOK
# =============================================================
def page_prediksi_satu():
    st.title("🔎 Prediksi Satu Blok / Rumah")
    model = fit_models(df_main, n_estimators=200, max_depth=None, min_samples_split=2)["rf_model"]
    ocean_opts = sorted(df_main["ocean_proximity"].dropna().unique().tolist())

    with st.form("form_satu"):
        c1, c2, c3 = st.columns(3)
        med_inc = c1.number_input("Median Income (puluhan ribu $)", 0.5, 15.0, 3.87, 0.1)
        age = c2.number_input("Housing Median Age", 1.0, 52.0, 29.0, 1.0)
        ocean = c3.selectbox("Ocean Proximity", ocean_opts)

        c4, c5, c6 = st.columns(3)
        rooms = c4.number_input("Total Rooms", 10.0, 40000.0, 2127.0, 50.0)
        bedrooms = c5.number_input("Total Bedrooms", 1.0, 7000.0, 435.0, 10.0)
        pop = c6.number_input("Population", 3.0, 40000.0, 1166.0, 50.0)

        c7, c8, c9 = st.columns(3)
        hh = c7.number_input("Households", 1.0, 7000.0, 409.0, 10.0)
        lon = c8.number_input("Longitude", -125.0, -114.0, -118.49, 0.05)
        lat = c9.number_input("Latitude", 32.0, 42.0, 34.26, 0.05)

        ok = st.form_submit_button("Prediksi Harga")

    if ok:
        row = pd.DataFrame([{
            "longitude": lon,
            "latitude": lat,
            "housing_median_age": age,
            "total_rooms": rooms,
            "total_bedrooms": bedrooms,
            "population": pop,
            "households": hh,
            "median_income": med_inc,
            "ocean_proximity": ocean,
            "rooms_per_household": rooms / hh,
            "bedrooms_per_room": bedrooms / rooms,
            "population_per_household": pop / hh,
        }])
        pred = model.predict(row)[0]
        st.success(f"Estimasi Median House Value: **${pred:,.2f}**")


# =============================================================
# HALAMAN 9: PREDIKSI MASSAL (CSV)
# =============================================================
def page_prediksi_massal():
    st.title("📄 Prediksi Massal (CSV)")
    model = fit_models(df_main, n_estimators=200, max_depth=None, min_samples_split=2)["rf_model"]
    up = st.file_uploader("Unggah file CSV dengan kolom fitur California Housing", type=["csv"])
    if up is not None:
        df_up = pd.read_csv(up)
        df_up["rooms_per_household"] = df_up["total_rooms"] / df_up["households"]
        df_up["bedrooms_per_room"] = df_up["total_bedrooms"] / df_up["total_rooms"]
        df_up["population_per_household"] = df_up["population"] / df_up["households"]
        df_up["prediksi_median_house_value"] = model.predict(df_up)
        st.dataframe(df_up.head(20), use_container_width=True)
        st.download_button(
            "Unduh Hasil Prediksi (CSV)",
            data=df_up.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_housing.csv",
            mime="text/csv",
        )


# =============================================================
# HALAMAN 10: KESIMPULAN & SARAN
# =============================================================
def page_kesimpulan():
    st.title("✅ Kesimpulan & Saran")
    st.write(
        "- **Rekomendasi Model:** Algoritma *Decision Tree Ensembles* (`RandomForestRegressor`) paling sesuai untuk data tabulasi "
        "California Housing karena mampu menangkap interaksi non-linear antar fitur lokasi, kepadatan, dan pendapatan.\n"
        "- **Dampak Preprocessing & Feature Engineering:** Pembuatan rasio rumah tangga menurunkan multikolinearitas (VIF maksimum turun dari `88,20` ke `3,29`), "
        "sementara isolasi `Pipeline` mencegah *data leakage*.\n"
        "- **Hasil Akhir:** Optimasi *Random Forest* menekan kesalahan prediksi (RMSE) dari **~$69.880** menjadi **$49.499,52** pada data uji."
    )


# =============================================================
# NAVIGASI SIDEBAR
# =============================================================
pg = st.navigation({
    "Pengantar": [
        st.Page(page_beranda, title="Beranda", icon="🏠", default=True),
        st.Page(page_tentang_dataset, title="Tentang Dataset", icon="🗄️"),
        st.Page(page_eda, title="Eksplorasi Data (EDA)", icon="📊"),
    ],
    "Pengolahan & Model": [
        st.Page(page_preprocessing, title="Preprocessing", icon="🎛️"),
        st.Page(page_pca, title="Reduksi Dimensi (PCA)", icon="🧬"),
        st.Page(page_optimasi, title="Teknik Optimasi", icon="🪄"),
        st.Page(page_evaluasi, title="Modelling & Evaluasi", icon="📈"),
    ],
    "Penerapan": [
        st.Page(page_prediksi_satu, title="Prediksi Satu Blok", icon="🔎"),
        st.Page(page_prediksi_massal, title="Prediksi Massal (CSV)", icon="📄"),
        st.Page(page_kesimpulan, title="Kesimpulan & Saran", icon="✅"),
    ],
})
pg.run()