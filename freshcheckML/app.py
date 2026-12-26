from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="FreshCheckML", page_icon="🥗", layout="centered")

MODEL_PATH = Path(__file__).resolve().parent / "freshcheck_hgb_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

# Pilihan dropdown diambil dari encoder, jadi selalu sama dengan data latih
prep = model.named_steps["prep"]
cat_cols = next(cols for name, _, cols in prep.transformers_ if name == "cat")
encoder = prep.named_transformers_["cat"].named_steps["onehot"]
options = {col: list(values) for col, values in zip(cat_cols, encoder.categories_)}

st.title("FreshCheckML")
st.write("Prediksi tingkat risiko limbah/pembusukan bahan makanan berdasarkan input manual.")

with st.form("predict_form"):
    col1, col2 = st.columns(2)

    with col1:
        cat_input = {col: st.selectbox(col, values) for col, values in options.items()}

    with col2:
        num_input = {
            "Purchase_Quantity": st.number_input("Purchase_Quantity", min_value=0, value=80, step=1),
            "Units_Sold": st.number_input("Units_Sold", min_value=0, value=70, step=1),
            "Remaining_Stock": st.number_input("Remaining_Stock", min_value=0, value=10, step=1),
            "Shelf_Life_Days": st.number_input("Shelf_Life_Days", min_value=0.0, value=4.0, step=0.5),
            "Storage_Temperature": st.number_input("Storage_Temperature", value=6.0, step=0.5),
            "Daily_Demand": st.number_input("Daily_Demand", min_value=0.0, value=75.0, step=1.0),
        }

    submitted = st.form_submit_button("Prediksi Waste_Level")

if submitted:
    input_df = pd.DataFrame([{**num_input, **cat_input}])
    st.subheader(f"Hasil Prediksi: {model.predict(input_df)[0]}")
    probs = model.predict_proba(input_df)[0]
    st.dataframe(
        pd.DataFrame({"Kelas": model.classes_, "Probabilitas": probs}),
        hide_index=True,
        use_container_width=True,
    )
