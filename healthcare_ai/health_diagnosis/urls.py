from django.urls import path
from . import views

urlpatterns = [
    path('predict/', views.PredictDiseaseView.as_view(), name='predict-disease'),
    path('train/', views.TrainModelView.as_view(), name='train-model'),
    path('health/', views.health_check, name='health-check'),
]
