import streamlit as st
import pandas as pd
import numpy as np
import joblib

# THE FIX: This must be the first Streamlit command
st.set_page_config(page_title="Laptop Price Predictor", page_icon="💻")

# 1. Load the model pipeline safely
@st.cache_resource
def load_model():
    # Ensure the filename matches the one exported in your notebook
    return joblib.load('laptop_price_predictor_model.joblib')

model = load_model()

# 2. Application Title
st.title("💻 Laptop Price Prediction App")
st.write("Enter the laptop specifications below to estimate the price.")

# ... rest of your input widgets and prediction logic ...
# 3. Create User-friendly Input Widgets
# Based on the categorical and numerical features identified in the notebook
col1, col2 = st.columns(2)

with col1:
    company = st.selectbox("Brand/Company", 
                           ['Apple', 'HP', 'Acer', 'Asus', 'Dell', 'Lenovo', 'Toshiba', 
                            'MSI', 'Samsung', 'Microsoft', 'Xiaomi', 'Vero', 'Razer', 
                            'Mediacom', 'Google', 'Fujitsu', 'Chuwi', 'LG', 'Huawei'])
    
    type_name = st.selectbox("Type of Laptop", 
                             ['Ultrabook', 'Notebook', 'Netbook', 'Gaming', '2 in 1 Convertible', 'Workstation'])
    
    ram = st.select_slider("RAM (in GB)", options=[2, 4, 6, 8, 12, 16, 24, 32, 64], value=8)
    
    os_system = st.selectbox("Operating System", ['Mac', 'Others', 'Windows'])
    
    weight = st.number_input("Weight of Laptop (kg)", min_value=0.5, max_value=5.0, value=2.0, step=0.1)

with col2:
    cpu_brand = st.selectbox("CPU Brand", 
                             ['Intel Core i5', 'Intel Core i7', 'AMD Processor', 'Intel Core i3', 'Other Intel Processor'])
    
    gpu_brand = st.selectbox("GPU Brand", ['Intel', 'AMD', 'Nvidia'])
    
    touchscreen = st.radio("Touchscreen?", ["No", "Yes"])
    ips = st.radio("IPS Panel?", ["No", "Yes"])
    
    ppi = st.number_input("Pixels Per Inch (PPI)", min_value=80.0, max_value=400.0, value=141.0)
    
    hdd = st.selectbox("HDD Storage (GB)", [0, 128, 256, 512, 1024, 2048])
    ssd = st.selectbox("SSD Storage (GB)", [0, 8, 16, 32, 64, 128, 256, 512, 1024])

# 4. Predict Button
if st.button("Predict Price"):
    # 5. Collect inputs into a DataFrame
    input_data = pd.DataFrame([{
        'Company': company,
        'TypeName': type_name,
        'Ram': ram,
        'Weight': weight,
        'TouchScreen': 1 if touchscreen == "Yes" else 0,
        'Ips': 1 if ips == "Yes" else 0,
        'Ppi': ppi,
        'Cpu_brand': cpu_brand,
        'HDD': hdd,
        'SSD': ssd,
        'Gpu_brand': gpu_brand,
        'Os': os_system
    }])

    # 6. Make Prediction
    # The notebook used log-transformation: y = np.log1p(df['Price'])
    # So we must use np.expm1 to get the actual price back.
    predicted_log_price = model.predict(input_data)
    final_price = np.expm1(predicted_log_price)[0]

    # Display results
    st.success(f"### Estimated Price: ${final_price:,.2f}")
    st.info("Note: This prediction is based on the Random Forest Regressor model.")

# Footer
st.markdown("---")
st.caption("Model trained on laptop specification dataset (2024-2026 version).")