# 🏏 IPL Match Winner Predictor

This project predicts the winner of an IPL match using a Machine Learning model (Random Forest Classifier). The model is optimized using **Hyperparameter Tuning** and validated with **Cross-Validation**.

## 🚀 Features
- **Streamlit UI**: Easy-to-use interface for match prediction.
- **Model Performance**: Displays Cross-Validation scores and Hyperparameter Tuning results directly in the app.
- **Machine Learning**: Uses `scikit-learn` for training and prediction.

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd CricketMatchPrediction
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

## 📂 Project Structure
- `app.py`: Streamlit application file.
- `train_model.py`: Script used to train the model, perform CV, and hyperparameter tuning.
- `model_results.pkl`: Saved model, encoders, and performance metrics.
- `data/`: Contains the IPL matches dataset.
- `requirements.txt`: List of Python dependencies.
