import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="centered",
)

@st.cache_resource
def load_model():
    return joblib.load("house_price_model.pkl")

model = load_model()

st.title("🏠 House Price Prediction System")
st.write(
    "Enter the property features below to predict the estimated house price "
    "using our trained Linear Regression model."
)

col1, col2 = st.columns(2)

with col1:
    med_inc = st.number_input(
        "Median Area Income (in $10,000s)",
        min_value=0.5,
        max_value=15.0,
        value=5.0,
        step=0.1,
    )
    house_age = st.slider(
        "House Age (Years)", min_value=1, max_value=52, value=20
    )
    ave_rooms = st.number_input(
        "Average Rooms", min_value=1.0, max_value=15.0, value=5.5, step=0.5
    )

with col2:
    ave_bedrms = st.number_input(
        "Average Bedrooms", min_value=0.5, max_value=5.0, value=1.2, step=0.1
    )
    latitude = st.number_input(
        "Latitude", min_value=32.5, max_value=42.0, value=34.05, step=0.01
    )
    longitude = st.number_input(
        "Longitude", min_value=-124.5, max_value=-114.0, value=-118.24, step=0.01
    )

if st.button("Predict House Price", type="primary"):
    input_df = pd.DataFrame(
        [[med_inc, house_age, ave_rooms, ave_bedrms, latitude, longitude]],
        columns=[
            "MedInc",
            "HouseAge",
            "AveRooms",
            "AveBedrms",
            "Latitude",
            "Longitude",
        ],
    )
    prediction = max(0.0, float(model.predict(input_df)[0]))
    st.success(f"Estimated House Price: **${prediction:,.2f}**")
