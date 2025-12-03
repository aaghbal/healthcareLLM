import os
import json
import logging
import traceback
import pandas as pd
from datetime import datetime
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.parsers import MultiPartParser, FormParser, JSONParser
from django.conf import settings
from django.http import JsonResponse, HttpResponse
from django.core.exceptions import ValidationError
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import ensure_csrf_cookie

from .serializers import PredictionInputSerializer, PredictionOutputSerializer, FileUploadSerializer
from ml.predict import DiseasePredictor
from ml.llm_explainer import LLMExplainer

# Set up logging
logger = logging.getLogger(__name__)

# Initialize the predictor and explainer with error handling
try:
    predictor = DiseasePredictor()
    llm_explainer = LLMExplainer()
    logger.info("Successfully initialized DiseasePredictor and LLMExplainer")
except Exception as e:
    logger.error(f"Error initializing ML components: {str(e)}")
    logger.error(traceback.format_exc())
    raise

class PredictDiseaseView(APIView):
    """API endpoint for disease prediction."""
    authentication_classes = []  # Disable authentication
    permission_classes = []     # Disable permissions
    
    @method_decorator(csrf_exempt)
    def dispatch(self, *args, **kwargs):
        return super().dispatch(*args, **kwargs)
    
    def options(self, request, *args, **kwargs):
        response = HttpResponse()
        response['Access-Control-Allow-Origin'] = '*'
        response['Access-Control-Allow-Methods'] = 'POST, OPTIONS, GET'
        response['Access-Control-Allow-Headers'] = 'Content-Type, X-CSRFToken, X-Requested-With, Authorization'
        response['Access-Control-Allow-Credentials'] = 'true'
        response['Access-Control-Max-Age'] = '86400'  # 24 hours
        return response
    
    def post(self, request, format=None):
        # Log the incoming request
        request_id = f"req_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        logger.info(f"[{request_id}] Received prediction request")
        
        try:
            # Validate input data
            serializer = PredictionInputSerializer(data=request.data)
            if not serializer.is_valid():
                logger.warning(f"[{request_id}] Validation failed: {serializer.errors}")
                return Response(
                    {
                        'error': 'Invalid input data',
                        'details': serializer.errors,
                        'request_id': request_id
                    },
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            try:
                # Get input data
                gender = serializer.validated_data['gender']
                symptoms = serializer.validated_data['symptoms']
                symptom_count = serializer.validated_data['symptom_count']
                
                logger.info(f"[{request_id}] Making prediction for {gender} with {symptom_count} symptoms")
                
                # Make prediction
                prediction_result = predictor.predict(gender, symptoms, symptom_count)
                logger.info(f"[{request_id}] Prediction successful")
                
                # Generate explanation using LLM
                try:
                    top_disease = prediction_result['top_prediction']['disease']
                    logger.debug(f"[{request_id}] Generating explanation for {top_disease}")
                    
                    explanation = llm_explainer.generate_explanation(
                        symptoms=symptoms,
                        predicted_disease=top_disease,
                        patient_gender=gender
                    )
                    logger.debug(f"[{request_id}] Explanation generated successfully")
                except Exception as e:
                    logger.error(f"[{request_id}] Error generating explanation: {str(e)}")
                    explanation = "Explanation could not be generated at this time."
                
                # Prepare response
                response_data = {
                    'prediction': prediction_result,
                    'explanation': explanation,
                    'request_id': request_id
                }
                
                # Validate response data
                output_serializer = PredictionOutputSerializer(data=response_data)
                if not output_serializer.is_valid():
                    logger.warning(f"[{request_id}] Response validation failed: {output_serializer.errors}")
                    # Still return the data but log the validation issues
                    logger.debug(f"[{request_id}] Original response data: {response_data}")
                
                logger.info(f"[{request_id}] Request completed successfully")
                return Response(response_data, status=status.HTTP_200_OK)
                
            except Exception as e:
                logger.error(f"[{request_id}] Prediction error: {str(e)}")
                logger.error(traceback.format_exc())
                return Response(
                    {
                        'error': 'An error occurred while processing your request.',
                        'request_id': request_id,
                        'details': str(e) if settings.DEBUG else None
                    },
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR
                )
                
        except Exception as e:
            logger.critical(f"[{request_id}] Unexpected error: {str(e)}")
            logger.critical(traceback.format_exc())
            return Response(
                {
                    'error': 'An unexpected error occurred.',
                    'request_id': request_id
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

class TrainModelView(APIView):
    """API endpoint for training the model with new data."""
    parser_classes = (MultiPartParser, FormParser, JSONParser)
    authentication_classes = []  # Disable authentication
    permission_classes = []     # Disable permissions
    
    @method_decorator(csrf_exempt)
    def dispatch(self, *args, **kwargs):
        return super().dispatch(*args, **kwargs)
    
    def options(self, request, *args, **kwargs):
        response = HttpResponse()
        response['Access-Control-Allow-Origin'] = '*'
        response['Access-Control-Allow-Methods'] = 'POST, OPTIONS, GET'
        response['Access-Control-Allow-Headers'] = 'Content-Type, X-CSRFToken, X-Requested-With, Authorization'
        response['Access-Control-Allow-Credentials'] = 'true'
        response['Access-Control-Max-Age'] = '86400'  # 24 hours
        return response
    
    def post(self, request, format=None):
        # Log the training request
        request_id = f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        logger.info(f"[{request_id}] Received model training request")
        
        try:
            # Validate the uploaded file
            serializer = FileUploadSerializer(data=request.data)
            if not serializer.is_valid():
                logger.warning(f"[{request_id}] File validation failed: {serializer.errors}")
                return Response(
                    {
                        'error': 'Invalid file',
                        'details': serializer.errors,
                        'request_id': request_id
                    },
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            try:
                file_obj = request.FILES['file']
                logger.info(f"[{request_id}] Processing file: {file_obj.name} ({file_obj.size} bytes)")
                
                # Create uploads directory if it doesn't exist
                upload_dir = os.path.join(settings.MEDIA_ROOT, 'uploads')
                os.makedirs(upload_dir, exist_ok=True)
                
                # Generate a unique filename to prevent conflicts
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                file_name = f"training_data_{timestamp}_{file_obj.name}"
                file_path = os.path.join(upload_dir, file_name)
                
                # Save the file in chunks to handle large files
                try:
                    with open(file_path, 'wb+') as destination:
                        for chunk in file_obj.chunks():
                            destination.write(chunk)
                    logger.info(f"[{request_id}] File saved to {file_path}")
                except IOError as e:
                    logger.error(f"[{request_id}] Error saving file: {str(e)}")
                    raise Exception("Could not save the uploaded file. Please try again.")
                
                # Train the model with the new data
                try:
                    logger.info(f"[{request_id}] Starting model training...")
                    from ml.train import DiseasePredictor as Trainer
                    trainer = Trainer()
                    results = trainer.train_from_file(file_path)
                    logger.info(f"[{request_id}] Model training completed successfully")
                    
                    # Clean up the uploaded file
                    try:
                        os.remove(file_path)
                        logger.debug(f"[{request_id}] Temporary file {file_path} removed")
                    except OSError as e:
                        logger.warning(f"[{request_id}] Could not remove temporary file {file_path}: {str(e)}")
                    
                    return Response({
                        'status': 'success',
                        'accuracy': results.get('accuracy', 0),
                        'report': results.get('report', 'No report available'),
                        'model_path': results.get('model_path', ''),
                        'request_id': request_id
                    }, status=status.HTTP_200_OK)
                    
                except Exception as e:
                    logger.error(f"[{request_id}] Training error: {str(e)}")
                    logger.error(traceback.format_exc())
                    
                    # Clean up the uploaded file in case of error
                    try:
                        if os.path.exists(file_path):
                            os.remove(file_path)
                    except OSError:
                        pass
                    
                    error_msg = str(e) if settings.DEBUG else "An error occurred during model training."
                    return Response(
                        {
                            'error': error_msg,
                            'request_id': request_id
                        },
                        status=status.HTTP_500_INTERNAL_SERVER_ERROR
                    )
                
            except Exception as e:
                logger.error(f"[{request_id}] Processing error: {str(e)}")
                logger.error(traceback.format_exc())
                return Response(
                    {
                        'error': 'Error processing the uploaded file.',
                        'request_id': request_id,
                        'details': str(e) if settings.DEBUG else None
                    },
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR
                )
                
        except Exception as e:
            logger.critical(f"[{request_id}] Unexpected error in training view: {str(e)}")
            logger.critical(traceback.format_exc())
            return Response(
                {
                    'error': 'An unexpected error occurred during training.',
                    'request_id': request_id
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

def health_check(request):
    """Health check endpoint.
    
    Returns a comprehensive health status of the application including:
    - API status
    - Model loading status
    - Database connection status
    - Disk space information
    """
    from django.db import connection
    import shutil
    
    health_data = {
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0',
        'components': {}
    }
    
    # Check database connection
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            db_status = 'connected'
    except Exception as e:
        db_status = f'error: {str(e)}'
        health_data['status'] = 'degraded'
    
    health_data['components']['database'] = {
        'status': db_status,
        'type': settings.DATABASES['default']['ENGINE'].split('.')[-1]
    }
    
    # Check model loading
    try:
        from ml.predict import DiseasePredictor
        predictor = DiseasePredictor()
        model_status = 'loaded'
    except Exception as e:
        model_status = f'error: {str(e)}'
        health_data['status'] = 'degraded'
    
    health_data['components']['model'] = {
        'status': model_status,
        'location': 'ml/model.pkl'
    }
    
    # Check disk space
    try:
        total, used, free = shutil.disk_usage('/')
        disk_status = {
            'total_gb': round(total / (2**30), 2),
            'used_gb': round(used / (2**30), 2),
            'free_gb': round(free / (2**30), 2),
            'free_percent': round((free / total) * 100, 2)
        }
        if disk_status['free_percent'] < 10:
            health_data['status'] = 'warning'
    except Exception as e:
        disk_status = f'error: {str(e)}'
    
    health_data['components']['disk'] = disk_status
    
    # Set appropriate status code
    status_code = 200 if health_data['status'] == 'healthy' else 503
    
    return JsonResponse(health_data, status=status_code)
