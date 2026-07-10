from django import forms
from .models import Prediction

MATERIAL_CATEGORIES = [
    ('Plastic', 'Plastic'),
    ('Organic', 'Organic'),
    ('Metal', 'Metal'),
    ('Glass', 'Glass'),
    ('Paper', 'Paper'),
    ('Hazardous', 'Hazardous'),
    ('E-Waste', 'E-Waste'),
    ('Other', 'Other')
]

class PredictionForm(forms.ModelForm):
    material_category = forms.ChoiceField(
        choices=MATERIAL_CATEGORIES, 
        widget=forms.Select(attrs={'class': 'form-select'})
    )
    
    class Meta:
        model = Prediction
        fields = [
            'waste_type', 'weight', 'moisture_content', 'toxicity_level', 
            'recyclability_score', 'processing_cost', 'recovery_rate', 'material_category'
        ]
        widgets = {
            'waste_type': forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'e.g. Plastic Bottle, Cardboard Box'}),
            'weight': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.01', 'placeholder': 'e.g. 1.25 (kg)'}),
            'moisture_content': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.1', 'placeholder': 'Percent % (e.g. 45.0)'}),
            'toxicity_level': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.1', 'placeholder': 'Scale 0 to 10 (e.g. 1.5)'}),
            'recyclability_score': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.1', 'placeholder': 'Scale 0 to 10 (e.g. 8.5)'}),
            'processing_cost': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.01', 'placeholder': 'e.g. 0.45 ($)'}),
            'recovery_rate': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.1', 'placeholder': 'Percent % (e.g. 80.0)'}),
        }
