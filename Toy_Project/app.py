import streamlit as st
import pickle
import numpy as np

# 1. Load the saved dictionary
with open('Toy_Project/web.pkl', 'rb') as file:
    bundle = pickle.load(file)

model = bundle['model']
scaler = bundle['scaler']

# 2. Build the UI inputs
st.title("Placement Predictor")
cgpa = st.number_input("Enter CGPA", min_value=0.0, max_value=10.0, step=0.1)
iq = st.number_input("Enter IQ", min_value=0, max_value=200, step=1)

# 3. Scale input and predict on button click
if st.button("Predict Placement"):
    raw_input = np.array([[cgpa, iq]])
    scaled_input = scaler.transform(raw_input)
    prediction = model.predict(scaled_input)[0]

    if prediction == 1:
        st.success("Placed!")
    else:
        st.error("Not Placed")
