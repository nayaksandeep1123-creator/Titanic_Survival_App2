import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# LOAD MODEL AND DATA
# ============================================

model = joblib.load("sgd_titanic_model.pkl")
scaler = joblib.load("scaler.pkl")

df = pd.read_csv("tested.csv")

# ============================================
# PAGE TITLE
# ============================================

st.title("Titanic Survival Prediction App")

st.write("Search passenger details and survival prediction")

# ============================================
# USER INPUT
# ============================================

name = st.text_input("Enter Passenger Name")

# ============================================
# SEARCH PASSENGER
# ============================================

if st.button("Search"):

    result = df[df['Name'].str.contains(name, case=False, na=False)]

    if len(result) > 0:

        st.success("Passenger Found!")

        # Display details
        st.subheader("Passenger Details")

        st.dataframe(result)

        # ============================================
        # VISUALIZATION
        # ============================================

        st.subheader("Visualization")

        # Gender Pie Chart
        sex_counts = result['Sex'].value_counts()

        fig1, ax1 = plt.subplots()

        ax1.pie(
            sex_counts,
            labels=sex_counts.index,
            autopct='%1.1f%%'
        )

        ax1.set_title("Gender Distribution")

        st.pyplot(fig1)

        # Passenger Class Chart
        fig2, ax2 = plt.subplots()

        sns.countplot(
            x='Pclass',
            data=result,
            ax=ax2
        )

        ax2.set_title("Passenger Class")

        st.pyplot(fig2)

        # ============================================
        # PREDICTION
        # ============================================

        st.subheader("Prediction Result")

        temp = result.copy()

        # Encoding
        temp['Sex'] = temp['Sex'].map({'male':1, 'female':0})
        temp['Embarked'] = temp['Embarked'].map({
            'S':0,
            'C':1,
            'Q':2
        })

        # Fill missing values
        temp['Age'].fillna(temp['Age'].median(), inplace=True)
        temp['Fare'].fillna(temp['Fare'].median(), inplace=True)

        # Features
        X = temp[[
            'Pclass',
            'Sex',
            'Age',
            'SibSp',
            'Parch',
            'Fare',
            'Embarked'
        ]]

        # Scaling
        X_scaled = scaler.transform(X)

        # Prediction
        prediction = model.predict(X_scaled)

        # Show result
        result['Prediction'] = prediction

        result['Prediction'] = result['Prediction'].map({
            1:'Survived',
            0:'Not Survived'
        })

        st.dataframe(result[['Name', 'Prediction']])

    else:
        st.error("Passenger Not Found")