
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("goals_model.pkl")

st.title("⚽ Football Goals Predictor")
st.write("Predict a player's goals based on their performance statistics.")

matches = st.number_input("Matches Played", min_value=0, value=24)
mins = st.number_input("Minutes Played", min_value=0, value=1758)
xg = st.number_input("Expected Goals (xG)", min_value=0.0, value=5.0)
xg_avg = st.number_input("xG Per Avg Match", min_value=0.0, value=0.2)
shots = st.number_input("Shots", min_value=0, value=40)
ontarget = st.number_input("Shots On Target", min_value=0, value=15)
shots_avg = st.number_input("Shots Per Avg Match", min_value=0.0, value=1.7)
ontarget_avg = st.number_input("On Target Per Avg Match", min_value=0.0, value=0.6)

if st.button("Predict Goals"):
    input_data = pd.DataFrame([[
        matches, mins, xg, xg_avg,
        shots, ontarget, shots_avg, ontarget_avg
    ]], columns=[
        'Matches_Played', 'Mins', 'xG', 'xG Per Avg Match',
        'Shots', 'OnTarget', 'Shots Per Avg Match',
        'On Target Per Avg Match'
    ])

    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Goals: {max(0, round(prediction))}")
