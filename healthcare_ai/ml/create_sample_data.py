import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import joblib

# Create necessary directories
os.makedirs('ml', exist_ok=True)

# Sample diseases and their common symptoms
DISEASE_DATA = {
    'Common Cold': {
        'symptoms': ['runny nose', 'sneezing', 'sore throat', 'cough', 'congestion'],
        'gender_ratio': {'male': 0.45, 'female': 0.55}
    },
    'Influenza': {
        'symptoms': ['fever', 'cough', 'sore throat', 'muscle aches', 'headache', 'fatigue'],
        'gender_ratio': {'male': 0.48, 'female': 0.52}
    },
    'Allergies': {
        'symptoms': ['sneezing', 'itchy eyes', 'runny nose', 'congestion', 'watery eyes'],
        'gender_ratio': {'male': 0.4, 'female': 0.6}
    },
    'Migraine': {
        'symptoms': ['severe headache', 'nausea', 'sensitivity to light', 'sensitivity to sound'],
        'gender_ratio': {'male': 0.3, 'female': 0.7}
    },
    'Stomach Flu': {
        'symptoms': ['nausea', 'vomiting', 'diarrhea', 'stomach pain', 'fever'],
        'gender_ratio': {'male': 0.5, 'female': 0.5}
    },
    'Sinusitis': {
        'symptoms': ['facial pain', 'headache', 'nasal congestion', 'loss of smell', 'cough'],
        'gender_ratio': {'male': 0.45, 'female': 0.55}
    },
    'Bronchitis': {
        'symptoms': ['cough', 'mucus production', 'fatigue', 'shortness of breath', 'chest discomfort'],
        'gender_ratio': {'male': 0.48, 'female': 0.52}
    },
    'Pneumonia': {
        'symptoms': ['cough with phlegm', 'fever', 'chills', 'difficulty breathing', 'chest pain'],
        'gender_ratio': {'male': 0.5, 'female': 0.5}
    },
    'Asthma': {
        'symptoms': ['wheezing', 'shortness of breath', 'chest tightness', 'coughing'],
        'gender_ratio': {'male': 0.4, 'female': 0.6}
    },
    'Urinary Tract Infection': {
        'symptoms': ['burning sensation when urinating', 'frequent urination', 'pelvic pain'],
        'gender_ratio': {'male': 0.2, 'female': 0.8}
    }
}

def generate_sample_data(num_samples=1000):
    """Generate a sample dataset for training."""
    data = []
    
    for disease, info in DISEASE_DATA.items():
        samples_per_disease = num_samples // len(DISEASE_DATA)
        
        for _ in range(samples_per_disease):
            # Randomly select gender based on disease's gender ratio
            gender = np.random.choice(
                ['male', 'female'], 
                p=[info['gender_ratio']['male'], info['gender_ratio']['female']]
            )
            
            # Randomly select 2-4 symptoms for this sample
            num_symptoms = np.random.randint(2, min(5, len(info['symptoms']) + 1))
            selected_symptoms = np.random.choice(info['symptoms'], num_symptoms, replace=False)
            symptom_text = ', '.join(selected_symptoms)
            
            data.append({
                'gender': gender,
                'symptoms': symptom_text,
                'symptom_count': len(selected_symptoms),
                'disease': disease
            })
    
    return pd.DataFrame(data)

def train_model(df):
    """Train a simple model on the generated data."""
    # Encode gender
    df['gender_encoded'] = df['gender'].map({'male': 0, 'female': 1})
    
    # Encode target variable
    le = LabelEncoder()
    y = le.fit_transform(df['disease'])
    
    # Vectorize symptoms
    vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
    X_text = vectorizer.fit_transform(df['symptoms'])
    
    # Combine features
    X_numeric = df[['gender_encoded', 'symptom_count']].values
    X = np.hstack([X_text.toarray(), X_numeric])
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    return model, vectorizer, le

def save_artifacts(model, vectorizer, label_encoder):
    """Save the trained model, vectorizer, and label encoder."""
    os.makedirs('ml', exist_ok=True)
    joblib.dump(model, 'ml/model.pkl')
    joblib.dump(vectorizer, 'ml/vectorizer.pkl')
    joblib.dump(label_encoder, 'ml/label_encoder.pkl')
    print("Model artifacts saved successfully.")

def main():
    print("Generating sample dataset...")
    df = generate_sample_data(1000)
    
    print("Training model...")
    model, vectorizer, label_encoder = train_model(df)
    
    print("Saving artifacts...")
    save_artifacts(model, vectorizer, label_encoder)
    
    # Save the sample dataset for reference
    df.to_csv('ml/sample_training_data.csv', index=False)
    print("Sample training data saved to 'ml/sample_training_data.csv'")
    
    print("\nTraining complete! Model artifacts saved in the 'ml' directory.")

if __name__ == "__main__":
    main()
