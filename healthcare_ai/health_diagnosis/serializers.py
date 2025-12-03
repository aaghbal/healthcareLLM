from rest_framework import serializers
import os

class PredictionInputSerializer(serializers.Serializer):
    gender = serializers.ChoiceField(
        choices=[('male', 'Male'), ('female', 'Female')],
        error_messages={
            'invalid_choice': 'Gender must be either "male" or "female".',
            'required': 'Gender is required.'
        }
    )
    symptoms = serializers.CharField(
        style={'base_template': 'textarea.html'},
        error_messages={
            'required': 'Please describe your symptoms.',
            'blank': 'Symptoms cannot be empty.'
        },
        min_length=3,  # Reduced from 10 to 3 to allow short symptom descriptions
        max_length=2000
    )
    symptom_count = serializers.IntegerField(
        min_value=1,
        max_value=50,
        error_messages={
            'min_value': 'Symptom count must be at least 1.',
            'max_value': 'Symptom count cannot exceed 50.',
            'invalid': 'Please enter a valid number.'
        }
    )
    
    def validate_symptoms(self, value):
        # Clean and validate the symptoms input
        value = value.strip()
        if not value:
            raise serializers.ValidationError("Please provide at least one symptom.")
        return value
    
    def validate(self, data):
        # Cross-validate symptom_count with actual symptoms provided
        if 'symptoms' in data and 'symptom_count' in data:
            # Count comma or space separated symptoms
            symptoms = [s.strip() for s in data['symptoms'].replace(',', ' ').split() if s.strip()]
            if not symptoms:
                raise serializers.ValidationError({
                    'symptoms': 'Please provide at least one valid symptom.'
                })
            
            # Make sure symptom_count is not greater than actual symptoms provided
            if data['symptom_count'] > len(symptoms):
                data['symptom_count'] = len(symptoms)
                
        return data

class PredictionOutputSerializer(serializers.Serializer):
    prediction = serializers.DictField()
    explanation = serializers.CharField(allow_blank=True, required=False)
    confidence = serializers.FloatField(min_value=0, max_value=1, required=False)
    
    def validate_prediction(self, value):
        required_keys = {'top_prediction', 'other_predictions'}
        if not all(key in value for key in required_keys):
            raise serializers.ValidationError("Prediction format is invalid.")
        return value

class FileUploadSerializer(serializers.Serializer):
    file = serializers.FileField(
        max_length=100,
        allow_empty_file=False,
        error_messages={
            'required': 'Please select a file to upload.',
            'empty': 'The uploaded file is empty.'
        }
    )
    
    def validate_file(self, value):
        valid_extensions = ['.xlsx', '.xls']
        ext = os.path.splitext(value.name)[1].lower()
        if ext not in valid_extensions:
            raise serializers.ValidationError(
                f'Unsupported file extension. Supported formats: {", ".join(valid_extensions)}'
            )
        
        # Check file size (max 10MB)
        max_size = 10 * 1024 * 1024  # 10MB
        if value.size > max_size:
            raise serializers.ValidationError('File size cannot exceed 10MB.')
            
        return value
