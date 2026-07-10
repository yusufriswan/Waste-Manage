from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from .models import Prediction
from .forms import PredictionForm
from clustering.ml_engine import predict_single_waste

@login_required
def predict_view(request):
    """
    Renders prediction parameters form, runs classification on submission, and shows history.
    """
    result = None
    recommendation = None
    
    if request.method == 'POST':
        form = PredictionForm(request.POST)
        if form.is_valid():
            prediction_instance = form.save(commit=False)
            prediction_instance.user = request.user
            
            # Extract attributes to run classification
            try:
                cluster_label, recommendation_text = predict_single_waste(
                    weight=form.cleaned_data['weight'],
                    moisture_content=form.cleaned_data['moisture_content'],
                    toxicity_level=form.cleaned_data['toxicity_level'],
                    recyclability_score=form.cleaned_data['recyclability_score'],
                    processing_cost=form.cleaned_data['processing_cost'],
                    recovery_rate=form.cleaned_data['recovery_rate'],
                    material_category=form.cleaned_data['material_category'],
                    waste_type=form.cleaned_data['waste_type']
                )
                
                prediction_instance.cluster_result = cluster_label
                prediction_instance.recommendation = recommendation_text
                prediction_instance.save()
                
                messages.success(request, "Waste classification prediction completed!")
                result = cluster_label
                recommendation = recommendation_text
            except Exception as e:
                messages.error(request, f"Failed to predict: {str(e)}. Make sure at least one dataset model is trained first.")
        else:
            messages.error(request, "Failed to submit prediction. Check inputs.")
    else:
        form = PredictionForm()

    # Get user predictions history
    history = Prediction.objects.filter(user=request.user).order_by('-prediction_date')
    
    context = {
        'form': form,
        'result': result,
        'recommendation': recommendation,
        'history': history,
    }
    return render(request, 'predict.html', context)
