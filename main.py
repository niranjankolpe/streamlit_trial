import streamlit as st
from sklearn.linear_model import LinearRegression
import numpy as np

import matplotlib.pyplot as plt

st.title("Simple Linear Regression Demo")

# Input data
X = st.text_input("Enter X values (comma separated):", "1,2,3,4,5")
y = st.text_input("Enter y values (comma separated):", "2,4,6,8,10")

X_vals = np.array([float(i) for i in X.split(",")]).reshape(-1,1)
y_vals = np.array([float(i) for i in y.split(",")])

model = LinearRegression().fit(X_vals, y_vals)
st.write("Coefficient:", model.coef_[0])
st.write("Intercept:", model.intercept_)
    
test = st.number_input("Enter a value to predict:")
print(test)
if test:
    print(test)
    st.write("Prediction:", model.predict([[test]])[0])
    print(test)

if st.button("Show some fancy chart"):
    # Visualization
    plt.scatter(X_vals, y_vals, color="blue", label="Data")
    plt.plot(X_vals, model.predict(X_vals), color="red", label="Regression Line")
    plt.legend()
    st.pyplot(plt)