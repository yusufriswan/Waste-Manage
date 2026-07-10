from django.urls import path
from .views import upload_dataset_view

app_name = 'dataset'
urlpatterns = [
    path('upload/', upload_dataset_view, name='upload'),
]
