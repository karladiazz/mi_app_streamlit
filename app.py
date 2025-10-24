import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

st.title("Regresión Lineal Simple - Ejemplo")

# Datos de ejemplo
x = np.array([1,2,3,4,5]).reshape(-1,1)
y = np.array([2,4,5,4,5])

# Mostrar datos
df = pd.DataFrame({"x":[1,2,3,4,5],"y":[2,4,5,4,5]})
st.write("Datos de ejemplo", df)

# Entrenar modelo
model = LinearRegression().fit(x,y)
coef = model.coef_[0]
intercept = model.intercept_

st.write(f"Modelo: y = {coef:.2f}·x + {intercept:.2f}")

# Predicción rápida
val = st.number_input("Ingresa un valor de x para predecir y", value=6)
pred = model.predict(np.array([[val]]))[0]
st.write(f"Predicción para x={val}: y ≈ {pred:.2f}")
