import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

def load_and_preprocess_data(filepath):
    # Load the dataset
    df = pd.read_csv(filepath)
    
    # Convert symptoms from string to list
    df['Symptoms'] = df['Symptoms'].apply(lambda x: [s.strip() for s in x.split(',')])
    
    # Get all unique symptoms
    all_symptoms = set()
    for symptoms in df['Symptoms']:
        all_symptoms.update(symptoms)
    all_symptoms = sorted(list(all_symptoms))
    
    # Create binary features for each symptom
    mlb = MultiLabelBinarizer()
    symptoms_encoded = mlb.fit_transform(df['Symptoms'])
    symptoms_df = pd.DataFrame(symptoms_encoded, columns=mlb.classes_)
    
    # Encode the target variable (disease)
    le = LabelEncoder()
    y = le.fit_transform(df['Disease'])
    
    # Combine all features
    X = pd.concat([
        df[['Age']],
        pd.get_dummies(df['Gender'], prefix='gender'),
        symptoms_df
    ], axis=1)
    
    return X, y, le, mlb, df['Gender'].unique()

def train_model(X, y):
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Initialize and train the model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Evaluate the model
    print("\nModel Evaluation:")
    print("-" * 50)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    return model, X_test, y_test

if __name__ == "__main__":
    # File path
    filepath = "Healthcare.csv"
    
    print("Loading and preprocessing data...")
    X, y, le, mlb, genders = load_and_preprocess_data(filepath)
    
    print("\nTraining the model...")
    model, X_test, y_test = train_model(X, y)
    
    # Save the model and encoders
    print("\nSaving the model and encoders...")
    joblib.dump(model, 'healthcare_model.joblib')
    joblib.dump(le, 'label_encoder.joblib')
    joblib.dump(mlb, 'mlb_encoder.joblib')
    
    print("\nTraining completed and model saved successfully!")
