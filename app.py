import pickle

import numpy as np
import plotly.express as px
import streamlit as st
from sklearn.datasets import fetch_california_housing


@st.cache_data
def load_data():
    return fetch_california_housing(as_frame=True).frame


@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


df = load_data()
model = load_model()

page = st.sidebar.radio("Page", ["EDA", "Predict"])

if page == "EDA":
    st.title("California Housing: EDA")

    st.subheader("Data")
    st.dataframe(df.head(100))
    st.dataframe(df.describe().T)

    st.subheader("Prices on the map")
    st.plotly_chart(px.scatter_map(df, lat="Latitude", lon="Longitude", color="MedHouseVal", opacity=0.5, zoom=4.5, height=500))

    st.subheader("Distribution")
    column = st.selectbox("Feature", df.columns)
    st.plotly_chart(px.histogram(df, x=column, nbins=50))

    st.subheader("Correlations")
    st.plotly_chart(px.imshow(df.corr().round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1))

else:
    st.title("California Housing: Predict")

    lat = st.slider("Latitude", 32.5, 42.0, 34.05)
    lon = st.slider("Longitude", -124.4, -114.3, -118.24)
    st.map({"lat": [lat], "lon": [lon]}, zoom=8, size=3000)

    med_inc = st.number_input("Median income ($10,000s)", 0.5, 15.0, 3.5)
    house_age = st.number_input("House age (years)", 1, 52, 29)
    ave_rooms = st.number_input("Average rooms", 1.0, 15.0, 5.2)
    ave_bedrms = st.number_input("Average bedrooms", 0.5, 5.0, 1.05)
    population = st.number_input("Population", 3, 10000, 1170)
    ave_occup = st.number_input("Average occupancy", 1.0, 10.0, 2.8)

    if st.button("Predict"):
        x = np.array([[med_inc, house_age, ave_rooms, ave_bedrms, population, ave_occup, lat, lon]])
        price = model.predict(x)[0] * 100000
        st.success(f"Predicted price: ${price:,.0f}")
