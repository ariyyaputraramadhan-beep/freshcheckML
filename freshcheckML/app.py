from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="FreshCheck AI", page_icon="🥗", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
CLF_PATH = BASE_DIR / "freshcheck_clf.joblib"
META_PATH = BASE_DIR / "freshcheck_meta.joblib"


@st.cache_resource
def load_artifacts():
    if not CLF_PATH.exists():
        raise FileNotFoundError(f"Model tidak ditemukan di: {CLF_PATH}")
    if not META_PATH.exists():
        raise FileNotFoundError(f"Metadata tidak ditemukan di: {META_PATH}")
    return joblib.load(CLF_PATH), joblib.load(META_PATH)


clf, meta = load_artifacts()

st.title("FreshCheck AI")
st.write("Prediksi tingkat risiko limbah/pembusukan bahan makanan berdasarkan input manual.")

with st.form("predict_form"):
    col1, col2 = st.columns(2)

    with col1:
        business_type = st.selectbox("Business_Type", ["Restaurant", "Cafeteria", "Supermarket"])
        food_category = st.selectbox("Food_Category", ["Bakery", "Fruits", "Dairy", "Vegetables", "Meat"])
        promotion = st.selectbox("Promotion", ["No", "Yes"])
        weather = st.selectbox("Weather", ["Sunny", "Cloudy", "Hot", "Rainy"])
        donation_made = st.selectbox("Donation_Made", ["No", "Yes"])

    with col2:
        purchase_qty = st.number_input("Purchase_Quantity", min_value=0, value=80, step=1)
        units_sold = st.number_input("Units_Sold", min_value=0, value=70, step=1)
        remaining_stock = st.number_input("Remaining_Stock", min_value=0, value=10, step=1)
        shelf_life_days = st.number_input("Shelf_Life_Days", min_value=0.0, value=4.0, step=0.5)
        storage_temp = st.number_input("Storage_Temperature", value=6.0, step=0.5)
        daily_demand = st.number_input("Daily_Demand", min_value=0.0, value=75.0, step=1.0)

    submitted = st.form_submit_button("Prediksi Waste_Level")


def build_features(raw_df: pd.DataFrame, meta_dict: dict) -> np.ndarray:
    num_cols = meta_dict.get("num_cols", [])
    cat_cols = meta_dict.get("cat_cols", [])
    medians = meta_dict.get("medians", {})
    modes = meta_dict.get("modes", {})
    categories = meta_dict.get("categories", {})

    num_parts = []
    for col in num_cols:
        val = raw_df[col].iloc[0] if col in raw_df.columns else medians.get(col, 0.0)
        val = medians.get(col, 0.0) if pd.isna(val) else float(val)
        num_parts.append(val)

    cat_parts = []
    for col in cat_cols:
        cats = categories.get(col, [])
        val = raw_df[col].iloc[0] if col in raw_df.columns else modes.get(col, "")
        val = "" if pd.isna(val) else str(val)
        # One-hot encoding sesuai urutan kategori saat metadata dibuat
        one_hot = [1.0 if c == val else 0.0 for c in cats]
        cat_parts.extend(one_hot)

    features = np.array(num_parts + cat_parts, dtype=np.float64).reshape(1, -1)
    expected_n = getattr(clf, "n_features_in_", features.shape[1])

    if features.shape[1] != expected_n:
        raise ValueError(
            f"Jumlah fitur ({features.shape[1]}) tidak cocok dengan model ({expected_n}). "
            "Pastikan encoding di Colab memakai OneHotEncoder dengan urutan yang sama."
        )
    return features


if submitted:
    input_df = pd.DataFrame([{
        "Purchase_Quantity": purchase_qty,
        "Units_Sold": units_sold,
        "Remaining_Stock": remaining_stock,
        "Shelf_Life_Days": shelf_life_days,
        "Storage_Temperature": storage_temp,
        "Daily_Demand": daily_demand,
        "Business_Type": business_type,
        "Food_Category": food_category,
        "Promotion": promotion,
        "Weather": weather,
        "Donation_Made": donation_made,
    }])

    try:
        X_feat = build_features(input_df, meta)
        pred = clf.predict(X_feat)[0]
        st.subheader(f"Hasil Prediksi: {pred}")

        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X_feat)[0]
            classes = getattr(clf, "classes_", meta.get("classes", range(len(probs))))
            prob_df = pd.DataFrame({"Kelas": classes, "Probabilitas": probs})
            st.dataframe(prob_df, hide_index=True, use_container_width=True)
    except ValueError as e:
        st.error(str(e))
