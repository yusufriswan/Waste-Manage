from django import forms
from .models import Dataset

class DatasetUploadForm(forms.ModelForm):
    class Meta:
        model = Dataset
        fields = ['file_path']
        widgets = {
            'file_path': forms.FileInput(attrs={'class': 'form-control', 'accept': '.csv'}),
        }
        labels = {
            'file_path': 'Select CSV Dataset File',
        }
