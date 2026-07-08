import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Set page config
st.set_page_config(page_title="Cricket Match Predictor", layout="wide")

# Load model and metrics
@st.cache_resource
def load_data():
    with open('model_results.pkl', 'rb') as f:
        return pickle.load(f)

data = load_data()
model = data['model']
encoders = data['encoders']
metrics = data['metrics']
features = metrics['features']

# --- Sidebar: Model Performance ---
st.sidebar.title("📊 Model Performance")
st.sidebar.markdown("### Cross-Validation")
st.sidebar.write(f"**Mean Accuracy:** {metrics['cv_mean']:.4f}")
st.sidebar.write(f"**Std Dev:** {metrics['cv_std']:.4f}")

st.sidebar.markdown("### Hyperparameter Tuning")
st.sidebar.write("**Best Parameters:**")
for param, val in metrics['best_params'].items():
    st.sidebar.write(f"- {param}: {val}")

st.sidebar.markdown("### Final Evaluation")
st.sidebar.write(f"**Test Accuracy:** {metrics['test_accuracy']:.4f}")

# --- Main UI ---
st.title("🏏 IPL Match Winner Predictor")
st.markdown("""
Predict the winner of an IPL match based on historical data. 
This model was trained using a **Random Forest Classifier** with **Hyperparameter Tuning** and **Cross-Validation**.
""")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Match Details")
    team1 = st.selectbox("Select Team 1", encoders['team1'].classes_)
    team2 = st.selectbox("Select Team 2", [t for t in encoders['team2'].classes_ if t != team1])
    city = st.selectbox("Select City", encoders['city'].classes_)
    venue = st.selectbox("Select Venue", encoders['venue'].classes_)

with col2:
    st.subheader("Toss Details")
    toss_winner = st.selectbox("Toss Winner", [team1, team2])
    toss_decision = st.selectbox("Toss Decision", encoders['toss_decision'].classes_)

if st.button("🔮 Predict Winner"):
    # Prepare input data
    input_dict = {
        'team1': team1,
        'team2': team2,
        'city': city,
        'toss_winner': toss_winner,
        'toss_decision': toss_decision,
        'venue': venue
    }
    
    # Encode inputs
    encoded_input = []
    for feat in features:
        val = str(input_dict[feat])
        try:
            # Check if value exists in encoder
            if val in encoders[feat].classes_:
                encoded_input.append(encoders[feat].transform([val])[0])
            else:
                # Handle unseen (shouldn't happen with selectbox)
                encoded_input.append(0)
        except:
            encoded_input.append(0)
            
    # Predict
    prediction_encoded = model.predict([encoded_input])[0]
    prediction_proba = model.predict_proba([encoded_input])[0]
    
    winner_name = encoders['winner'].inverse_transform([prediction_encoded])[0]
    confidence = np.max(prediction_proba) * 100
    
    st.divider()
    st.balloons()
    st.success(f"### Predicted Winner: **{winner_name}**")
    st.info(f"Confidence Level: **{confidence:.2f}%**")

st.divider()
st.markdown("### ℹ️ About the Dataset")
st.write("The dataset contains IPL match records from 2008 onwards, including details like teams, toss, venue, and city.")
