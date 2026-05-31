# src/train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
import os
warnings.filterwarnings('ignore')

# ------------------------------
# 1. Load and prepare data
# ------------------------------
def load_data(filepath='data/heart_disease_uci.csv'):
    df = pd.read_csv(filepath)
    # Drop 'id' and 'dataset' – they are not clinically relevant
    df.drop(['id', 'dataset'], axis=1, inplace=True, errors='ignore')
    # Convert target: 0 = no disease, 1 = disease (num >=1)
    df['target'] = (df['num'] > 0).astype(int)
    df.drop('num', axis=1, inplace=True)
    return df

# ------------------------------
# 2. Define feature groups
# ------------------------------
def get_feature_groups(df):
    numeric_features = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak']
    # 'ca' is numeric but has missing values (object type sometimes)
    # convert to numeric first
    df['ca'] = pd.to_numeric(df['ca'], errors='coerce')
    numeric_features.append('ca')
    
    categorical_features = ['sex',
                            'cp',
                            'fbs',
                            'restecg',
                            'exang',
                            'slope',
                            'thal']      # 0–3]
    return numeric_features, categorical_features

# ------------------------------
# 3. Build preprocessing pipeline
# ------------------------------
def build_preprocessor(numeric_features, categorical_features):
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    return preprocessor

# ------------------------------
# 4. Model training with hyperparameter tuning
# ------------------------------
def train_best_model(X_train, y_train, preprocessor):
    models = {
        'Random Forest': RandomForestClassifier(random_state=42),
        'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss'),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'SVM': SVC(probability=True, random_state=42)
    }
    
    param_grids = {
        'Random Forest': {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [10, 20, None],
            'classifier__min_samples_split': [2, 5]
        },
        'XGBoost': {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [3, 6, 10],
            'classifier__learning_rate': [0.01, 0.1, 0.2]
        }
    }
    
    best_model = None
    best_score = 0
    best_name = ""
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
        
        if name in param_grids:
            grid = param_grids[name]
            grid['classifier__random_state'] = [42]  # ensure reproducibility
            search = GridSearchCV(pipeline, grid, cv=5, scoring='accuracy', n_jobs=-1)
            search.fit(X_train, y_train)
            best_estimator = search.best_estimator_
            score = search.best_score_
            print(f"  Best CV accuracy: {score:.4f} – Params: {search.best_params_}")
        else:
            pipeline.fit(X_train, y_train)
            scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='accuracy')
            best_estimator = pipeline
            score = scores.mean()
            print(f"  CV accuracy: {score:.4f} (+/- {scores.std():.4f})")
        
        if score > best_score:
            best_score = score
            best_model = best_estimator
            best_name = name
    
    print(f"\nBest model: {best_name} with CV accuracy {best_score:.4f}")
    return best_model

# ------------------------------
# 5. Evaluate on test set
# ------------------------------
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    return acc

# ------------------------------
# 6. Save pipeline
# ------------------------------
def save_pipeline(pipeline, filepath='models/heart_disease_pipeline.pkl'):
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, filepath)
    print(f"\nPipeline saved to {filepath}")

# ------------------------------
# MAIN EXECUTION
# ------------------------------
if __name__ == '__main__':
    # Load
    df = load_data()
    print("Data shape:", df.shape)
    print("Target distribution:\n", df['target'].value_counts())
    
    # Prepare features & target
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Get feature groups (required after converting 'ca')
    numeric_features, categorical_features = get_feature_groups(df)
    
    # Build preprocessor (will be used inside pipeline)
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    
    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    # Train best model (includes pipeline)
    final_pipeline = train_best_model(X_train, y_train, preprocessor)
    
    # Evaluate
    evaluate_model(final_pipeline, X_test, y_test)
    
    # Save
    save_pipeline(final_pipeline)