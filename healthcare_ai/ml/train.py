import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import json

class DiseasePredictor:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.label_encoder = {}
        self.reverse_label_encoder = {}

    def load_data(self, file_path):
        """Load and preprocess the dataset."""
        try:
            df = pd.read_excel(file_path)
            
            # Check if required columns exist
            required_columns = ['Gender', 'Symptoms', 'Symptom_Count', 'Disease']
            if not all(col in df.columns for col in required_columns):
                raise ValueError("Missing required columns in the dataset")
                
            return df
        except Exception as e:
            raise Exception(f"Error loading data: {str(e)}")

    def preprocess_data(self, df):
        """Preprocess the data for model training."""
        try:
            # Convert gender to numerical
            df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
            
            # Create label encoding for diseases
            unique_diseases = df['Disease'].unique()
            self.label_encoder = {disease: idx for idx, disease in enumerate(unique_diseases)}
            self.reverse_label_encoder = {idx: disease for disease, idx in self.label_encoder.items()}
            
            # Save the label encoder for later use
            with open('ml/label_encoder.json', 'w') as f:
                json.dump(self.label_encoder, f)
            
            # Convert symptoms to TF-IDF features
            X_symptoms = self.vectorizer.fit_transform(df['Symptoms'].astype(str))
            
            # Combine features
            X_gender = df[['Gender', 'Symptom_Count']].values
            X = np.hstack((X_symptoms.toarray(), X_gender))
            
            # Encode target variable
            y = df['Disease'].map(self.label_encoder).values
            
            return X, y
            
        except Exception as e:
            raise Exception(f"Error preprocessing data: {str(e)}")

    def train(self, X, y):
        """Train the model."""
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            self.model.fit(X_train, y_train)
            
            # Evaluate the model
            y_pred = self.model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, zero_division=0)
            
            print(f"Model trained with accuracy: {accuracy:.4f}")
            print("\nClassification Report:")
            print(report)
            
            return accuracy, report
            
        except Exception as e:
            raise Exception(f"Error training model: {str(e)}")
    
    def save_model(self):
        """Save the trained model and vectorizer."""
        try:
            # Create ml directory if it doesn't exist
            os.makedirs('ml', exist_ok=True)
            
            # Save model and vectorizer
            joblib.dump(self.model, 'ml/model.pkl')
            joblib.dump(self.vectorizer, 'ml/vectorizer.pkl')
            
            print("Model and vectorizer saved successfully")
            
        except Exception as e:
            raise Exception(f"Error saving model: {str(e)}")
    
    def train_from_file(self, file_path):
        """Complete training pipeline from data file."""
        try:
            # Load data
            print(f"Loading data from {file_path}...")
            df = self.load_data(file_path)
            
            # Preprocess data
            print("Preprocessing data...")
            X, y = self.preprocess_data(df)
            
            # Train model
            print("Training model...")
            accuracy, report = self.train(X, y)
            
            # Save model
            self.save_model()
            
            return {
                'accuracy': accuracy,
                'report': report,
                'model_path': 'ml/model.pkl',
                'vectorizer_path': 'ml/vectorizer.pkl',
                'label_encoder_path': 'ml/label_encoder.json'
            }
            
        except Exception as e:
            raise Exception(f"Training failed: {str(e)}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train disease prediction model')
    parser.add_argument('--data', type=str, required=True, help='Path to the Excel file containing training data')
    args = parser.parse_args()
    
    predictor = DiseasePredictor()
    results = predictor.train_from_file(args.data)
    print("\nTraining completed successfully!")
