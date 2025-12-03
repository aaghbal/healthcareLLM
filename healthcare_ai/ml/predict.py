import joblib
import json
import numpy as np
from pathlib import Path

class DiseasePredictor:
    def __init__(self, model_path='ml/model.pkl', 
                 vectorizer_path='ml/vectorizer.pkl',
                 label_encoder_path='ml/label_encoder.pkl'):
        """Initialize the predictor with trained models and encoders."""
        try:
            # Load the model, vectorizer, and label encoder
            self.model = joblib.load(model_path)
            self.vectorizer = joblib.load(vectorizer_path)
            self.label_encoder = joblib.load(label_encoder_path)
            
            # Create reverse mapping for label encoder
            self.reverse_label_encoder = {
                i: label for i, label in enumerate(self.label_encoder.classes_)
            }
                
        except Exception as e:
            raise Exception(f"Error loading model or vectorizer: {str(e)}")
    
    def preprocess_input(self, gender, symptoms, symptom_count):
        """Preprocess the input data for prediction."""
        try:
            # Convert gender to numerical
            gender_map = {'male': 1, 'female': 0}
            gender_num = gender_map.get(gender.lower(), 0)  # Default to female if not found
            
            # Convert symptoms to TF-IDF features
            symptoms_tfidf = self.vectorizer.transform([symptoms])
            
            # Combine features
            gender_count = np.array([[gender_num, symptom_count]])
            X = np.hstack((symptoms_tfidf.toarray(), gender_count))
            
            return X
            
        except Exception as e:
            raise Exception(f"Error preprocessing input: {str(e)}")
    
    def predict(self, gender, symptoms, symptom_count):
        """Make a prediction based on input features."""
        try:
            # Preprocess input
            X = self.preprocess_input(gender, symptoms, symptom_count)
            
            # Make prediction
            prediction = self.model.predict(X)
            probabilities = self.model.predict_proba(X)
            
            # Get top 3 predictions with probabilities
            top_n = 3
            top_indices = probabilities.argsort()[0][-top_n:][::-1]
            top_diseases = [self.reverse_label_encoder[idx] for idx in top_indices]
            top_probabilities = [float(prob) for prob in probabilities[0][top_indices]]
            
            # Format results
            results = []
            for disease, prob in zip(top_diseases, top_probabilities):
                results.append({
                    'disease': disease,
                    'probability': round(prob * 100, 2)  # Convert to percentage
                })
            
            return {
                'top_prediction': results[0],
                'other_predictions': results[1:]
            }
            
        except Exception as e:
            raise Exception(f"Error making prediction: {str(e)}")

def get_predictor():
    """Helper function to get a predictor instance."""
    base_dir = Path(__file__).parent.parent
    return DiseasePredictor(
        model_path=base_dir / 'ml' / 'model.pkl',
        vectorizer_path=base_dir / 'ml' / 'vectorizer.pkl',
        label_encoder_path=base_dir / 'ml' / 'label_encoder.json'
    )
