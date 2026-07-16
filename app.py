import streamlit as st
import pandas as pd
import pickle

# Load files
model = pickle.load(open('laptop_price_model.pkl', 'rb'))
encoders = pickle.load(open('encoders.pkl', 'rb'))
columns = pickle.load(open('columns.pkl', 'rb'))

# Load dataset for dropdown values
df = pd.read_csv('cleaned_laptopPrice.csv')

st.title("💻 Laptop Price Prediction System")

brand = st.selectbox('Brand', sorted(df['brand'].astype(str).unique()))
processor_brand = st.selectbox('Processor Brand', sorted(df['processor_brand'].astype(str).unique()))
processor_name = st.selectbox('Processor Name', sorted(df['processor_name'].astype(str).unique()))
processor_gnrtn = st.selectbox('Processor Generation', sorted(df['processor_gnrtn'].astype(str).unique()))
ram_gb = st.selectbox('RAM (GB)', sorted(df['ram_gb'].unique()))
ram_type = st.selectbox('RAM Type', sorted(df['ram_type'].astype(str).unique()))
ssd = st.selectbox('SSD', sorted(df['ssd'].unique()))
hdd = st.selectbox('HDD', sorted(df['hdd'].unique()))
os = st.selectbox('Operating System', sorted(df['os'].astype(str).unique()))
os_bit = st.selectbox('OS Bit', sorted(df['os_bit'].astype(str).unique()))
graphic_card_gb = st.selectbox('Graphic Card (GB)', sorted(df['graphic_card_gb'].unique()))
weight = st.selectbox('Weight', sorted(df['weight'].astype(str).unique()))
warranty = st.selectbox('Warranty', sorted(df['warranty'].astype(str).unique()))
touchscreen = st.selectbox('Touchscreen', sorted(df['Touchscreen'].astype(str).unique()))
msoffice = st.selectbox('MS Office', sorted(df['msoffice'].astype(str).unique()))
rating = st.selectbox('Rating', sorted(df['rating'].unique()))
num_ratings = st.number_input('Number of Ratings', min_value=0, value=0)
num_reviews = st.number_input('Number of Reviews', min_value=0, value=0)

if st.button('Predict Price'):

    data = pd.DataFrame({
        'brand': [brand],
        'processor_brand': [processor_brand],
        'processor_name': [processor_name],
        'processor_gnrtn': [processor_gnrtn],
        'ram_gb': [ram_gb],
        'ram_type': [ram_type],
        'ssd': [ssd],
        'hdd': [hdd],
        'os': [os],
        'os_bit': [os_bit],
        'graphic_card_gb': [graphic_card_gb],
        'weight': [weight],
        'warranty': [warranty],
        'Touchscreen': [touchscreen],
        'msoffice': [msoffice],
        'rating': [rating],
        'Number of Ratings': [num_ratings],
        'Number of Reviews': [num_reviews]
    })

    # Apply same encoders used during training
    for col in encoders:
        if col in data.columns:
            data[col] = encoders[col].transform(
                data[col].astype(str)
            )

    # Same column order as training
    data = data[columns]

    prediction = model.predict(data)

    st.success(f"Estimated Laptop Price: ₹ {prediction[0]:,.0f}")