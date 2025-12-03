import os
from openai import OpenAI
from dotenv import load_dotenv

class LLMExplainer:
    def __init__(self, api_key=None):
        """Initialize the LLM explainer with API key.
        
        Args:
            api_key (str, optional): OpenAI API key. Defaults to None.
        """
        self.client = None
        self.enabled = False
        
        try:
            # Load environment variables from .env file
            load_dotenv()
            
            # Get API key from arguments or environment
            api_key = api_key or os.getenv('OPENAI_API_KEY')
            
            if not api_key:
                print("Warning: OpenAI API key not provided. Running in limited mode without LLM explanations.")
                return
                
            # Initialize OpenAI client
            self.client = OpenAI(api_key=api_key)
            self.enabled = True
                
        except Exception as e:
            print(f"Warning: Could not initialize LLM explainer: {str(e)}. Running in limited mode.")
            self.enabled = False
    
    def generate_explanation(self, symptoms, predicted_disease, patient_gender=None):
        """Generate an explanation for the predicted disease based on symptoms.
        
        Args:
            symptoms (str): Patient's reported symptoms
            predicted_disease (str): The disease predicted by the model
            patient_gender (str, optional): Patient's gender. Defaults to None.
            
        Returns:
            str: Explanation text or None if explanation couldn't be generated
        """
        if not self.enabled or not self.client:
            return self._get_fallback_explanation(predicted_disease)
            
        try:
            # Prepare the prompt
            prompt = f"""You are a medical assistant. Given the following information:
            
            Patient's reported symptoms: {symptoms}
            """
            
            if patient_gender:
                prompt += f"\nPatient's gender: {patient_gender}"
            
            prompt += f"""
            
            And the predicted condition: {predicted_disease}
            
            Please provide a clear, concise, and empathetic explanation that includes:
            1. What the condition {predicted_disease} means in simple terms
            2. How the reported symptoms might relate to this condition
            3. Common causes or risk factors
            4. Recommended next steps (e.g., when to see a doctor, self-care tips)
            5. Any warning signs that would require immediate medical attention
            
            Format your response in clear, easy-to-understand language suitable for a patient.
            """
            
            # Call the OpenAI API
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful and empathetic medical assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=500
            )
            
            # Extract and return the generated text
            explanation = response.choices[0].message.content.strip()
            return explanation
            
        except Exception as e:
            print(f"Warning: Error generating LLM explanation: {str(e)}")
            return self._get_fallback_explanation(predicted_disease)
    
    def _get_fallback_explanation(self, disease):
        """Generate a fallback explanation when LLM is not available."""
        fallback_explanations = {
            'Common Cold': 'A mild viral infection of the nose and throat. Rest and hydration are recommended.',
            'Influenza': 'A viral infection that attacks the respiratory system. Get plenty of rest and stay hydrated.',
            'Allergies': 'An immune system response to a foreign substance. Antihistamines may help relieve symptoms.',
            'Migraine': 'A severe headache that can cause throbbing pain, often accompanied by nausea and sensitivity to light and sound.',
            'Stomach Flu': 'An intestinal infection marked by diarrhea, cramps, and vomiting. Rest and hydration are important.',
            'Sinusitis': 'Inflammation of the sinuses that can cause congestion, pain, and pressure in the face.',
            'Bronchitis': 'Inflammation of the bronchial tubes, which carry air to your lungs. It often causes coughing and mucus production.',
            'Pneumonia': 'Infection that inflames air sacs in one or both lungs, which may fill with fluid.',
            'Asthma': 'A condition in which your airways narrow and swell and may produce extra mucus.',
            'Urinary Tract Infection': 'An infection in any part of the urinary system, most commonly the bladder.'
        }
        
        return fallback_explanations.get(disease, 
            f"{disease} has been identified as a possible condition. Please consult with a healthcare professional for a detailed explanation and treatment plan.")

def get_llm_explainer(api_key=None):
    """Helper function to get an LLM explainer instance."""
    return LLMExplainer(api_key=api_key)
