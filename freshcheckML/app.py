from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="FreshCheck AI", page_icon="🥗", layout="centered")

MODEL_PATH = Path(__file__).resolve().parent / "freshcheck_hgb_model.joblib"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model tidak ditemukan di: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


model = load_model()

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

    pred = model.predict(input_df)[0]
    st.subheader(f"Hasil Prediksi: {pred}")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_df)[0]
        prob_df = pd.DataFrame({"Kelas": model.classes_, "Probabilitas": probs})
        st.dataframe(prob_df, hide_index=True, use_container_width=True)
