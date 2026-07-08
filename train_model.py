import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Load combined dataset
df = pd.read_csv('data/combined_matches.csv')

# Preprocessing
features = ['team1', 'team2', 'city', 'toss_winner', 'toss_decision', 'venue']
target = 'winner'

# Drop rows where winner is NaN
df = df.dropna(subset=[target])
df['city'] = df['city'].fillna('Unknown')

# We need encoders that handle ALL possible values across all formats
all_results = {}

for fmt in ['T20', 'ODI', 'Test']:
    fmt_df = df[df['format'] == fmt].copy()
    
    encoders = {}
    for col in features + [target]:
        le = LabelEncoder()
        all_values = fmt_df[col].astype(str).unique().tolist()
        le.fit(all_values)
        fmt_df[col] = le.transform(fmt_df[col].astype(str))
        encoders[col] = le

    X = fmt_df[features]
    y = fmt_df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Models to compare
    models = {
        'Random Forest': RandomForestClassifier(random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
    }

    fmt_metrics = {}
    best_model_overall = None
    best_acc = -1

    for name, model in models.items():
        # Cross-Validation
        cv_scores = cross_val_score(model, X, y, cv=3)
        
        # Hyperparameter Tuning (for Random Forest as an example)
        if name == 'Random Forest':
            param_grid = {'n_estimators': [50, 100], 'max_depth': [None, 10]}
            grid_search = GridSearchCV(model, param_grid, cv=3)
            grid_search.fit(X_train, y_train)
            model = grid_search.best_estimator_
            best_params = grid_search.best_params_
        else:
            model.fit(X_train, y_train)
            best_params = "Default"

        y_pred = model.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        
        fmt_metrics[name] = {
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'test_accuracy': test_acc,
            'best_params': best_params
        }
        
        if test_acc > best_acc:
            best_acc = test_acc
            best_model_overall = model

    all_results[fmt] = {
        'model': best_model_overall,
        'encoders': encoders,
        'metrics': fmt_metrics,
        'features': features
    }

with open('model_results.pkl', 'wb') as f:
    pickle.dump(all_results, f)

print("All formats trained and saved to model_results.pkl")
