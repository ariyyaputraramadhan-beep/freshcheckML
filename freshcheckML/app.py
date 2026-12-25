from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="FreshCheck AI", page_icon="🥗", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "food_waste_dataset.csv"
TARGET_COL = "Waste_Level"
DROP_COLS = ["Inventory_ID", "Date", "Waste_Quantity", "Waste_Reason", TARGET_COL]


@st.cache_resource
def load_and_train_model():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    y = df[TARGET_COL]

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ]
    )

    model = Pipeline([
        ("prep", preprocessor),
        (
            "clf",
            HistGradientBoostingClassifier(
                random_state=42,
                l2_regularization=1.2233063209765618,
                learning_rate=0.021271934939549132,
                max_iter=148,
                max_leaf_nodes=41,
                min_samples_leaf=37,
            ),
        ),
    ])

    model.fit(X, y)
    return model


model = load_and_train_model()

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
