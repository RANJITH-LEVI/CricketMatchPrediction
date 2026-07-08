import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv('data/ipl_matches.csv')

# Preprocessing
# We want to predict 'winner' based on 'team1', 'team2', 'city', 'toss_winner', 'toss_decision', 'venue'
features = ['team1', 'team2', 'city', 'toss_winner', 'toss_decision', 'venue']
target = 'winner'

# Drop rows where winner is NaN
df = df.dropna(subset=[target])

# Fill missing city with 'Unknown'
df['city'] = df['city'].fillna('Unknown')

# Encode categorical variables
encoders = {}
for col in features + [target]:
    le = LabelEncoder()
    # Handle unseen labels by fitting on all unique values in the column
    all_values = df[col].astype(str).unique().tolist()
    le.fit(all_values)
    df[col] = le.transform(df[col].astype(str))
    encoders[col] = le

X = df[features]
y = df[target]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 1. Cross-Validation (Baseline)
rf_baseline = RandomForestClassifier(random_state=42)
cv_scores = cross_val_score(rf_baseline, X, y, cv=5)
print(f"Baseline CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# 2. Hyperparameter Tuning using GridSearchCV
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(estimator=rf_baseline, param_grid=param_grid, cv=3, n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
print(f"Best Parameters: {grid_search.best_params_}")

# Evaluate
y_pred = best_model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {test_accuracy:.4f}")

# Save model, encoders, and metrics
results = {
    'model': best_model,
    'encoders': encoders,
    'metrics': {
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'best_params': grid_search.best_params_,
        'test_accuracy': test_accuracy,
        'features': features
    }
}

with open('model_results.pkl', 'wb') as f:
    pickle.dump(results, f)

print("Model and metrics saved to model_results.pkl")
