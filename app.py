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

all_data = load_data()

# --- Sidebar: Format Selection ---
st.sidebar.title("⚙️ Settings")
format_choice = st.sidebar.selectbox("Select Cricket Format", ["T20", "ODI", "Test"])

data = all_data[format_choice]
model = data['model']
encoders = data['encoders']
metrics = data['metrics']
features = data['features']

# --- Sidebar: Model Performance ---
st.sidebar.title("📊 Model Comparison (CV)")
for model_name, m_data in metrics.items():
    st.sidebar.markdown(f"### {model_name}")
    st.sidebar.write(f"**CV Mean Accuracy:** {m_data['cv_mean']:.4f}")
    st.sidebar.write(f"**Test Accuracy:** {m_data['test_accuracy']:.4f}")
    if m_data['best_params'] != "Default":
        st.sidebar.write("**Best Params:**")
        st.sidebar.json(m_data['best_params'])
    st.sidebar.divider()

# --- Main UI ---
st.title(f"🏏 {format_choice} Match Winner Predictor")
st.markdown(f"""
Predict the winner of a **{format_choice}** match. 
The system automatically filters teams and venues based on the selected format.
""")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Match Details")
    team1 = st.selectbox("Select Team 1", sorted(encoders['team1'].classes_))
    team2 = st.selectbox("Select Team 2", sorted([t for t in encoders['team2'].classes_ if t != team1]))
    city = st.selectbox("Select City", sorted(encoders['city'].classes_))
    venue = st.selectbox("Select Venue", sorted(encoders['venue'].classes_))

with col2:
    st.subheader("Toss Details")
    toss_winner = st.selectbox("Toss Winner", sorted([team1, team2]))
    toss_decision = st.selectbox("Toss Decision", sorted(encoders['toss_decision'].classes_))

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
            if val in encoders[feat].classes_:
                encoded_input.append(encoders[feat].transform([val])[0])
            else:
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
st.markdown("### ℹ️ Format Information")
st.write(f"Currently showing prediction logic for **{format_choice}** matches.")
st.write("Teams and venues are dynamically filtered to match the selected format.")
