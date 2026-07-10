from django.urls import path
from .views import predict_view

app_name = 'prediction'
urlpatterns = [
    path('predict/', predict_view, name='predict'),
]
