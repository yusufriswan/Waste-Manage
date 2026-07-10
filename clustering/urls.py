from django.urls import path
from .views import train_model_view, view_results_view

app_name = 'clustering'
urlpatterns = [
    path('train/', train_model_view, name='train'),
    path('results/', view_results_view, name='results'),
]
