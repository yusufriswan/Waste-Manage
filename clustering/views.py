from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from dataset.models import Dataset
from .models import TrainingResult
from .ml_engine import (
    preprocess_csv, fit_transform_features, generate_partial_multiviews, 
    train_clustering_and_lda, generate_plots
)
import pandas as pd
import os

@login_required
def train_model_view(request):
    """
    Triggers model training on selected dataset, computes metrics, and generates visualization plots.
    """
    datasets = Dataset.objects.all().order_by('-upload_date')
    selected_dataset = None
    results = None
    plots = {}
    
    if request.method == 'POST':
        dataset_id = request.POST.get('dataset_id')
        if not dataset_id:
            messages.error(request, "Please select a dataset to train on.")
            return redirect('clustering:train')
            
        try:
            selected_dataset = Dataset.objects.get(pk=dataset_id)
            cvs_path = selected_dataset.file_path.path
            
            # 1. Load CSV with Pandas
            df = pd.read_csv(cvs_path)
            
            # 2. Cleanup and preprocess
            df_clean = preprocess_csv(df)
            
            # 3. Scaling & encoding
            scaled_df, scalers, encoders = fit_transform_features(df_clean)
            
            # 4. Partial view generation
            X_combined, V1, V2, V3 = generate_partial_multiviews(scaled_df, missing_rate=0.20)
            
            # 5. Train clustering + LDA
            kmeans, lda, labels, lda_coords, sil_score, db_score, ch_score = train_clustering_and_lda(X_combined, df_clean)
            
            # 6. Save results to Database
            results = TrainingResult.objects.create(
                dataset=selected_dataset,
                silhouette_score=round(sil_score, 4),
                davies_bouldin_score=round(db_score, 4),
                calinski_harabasz_score=round(ch_score, 4)
            )
            
            # 7. Generate visualization plots
            plots = generate_plots(df_clean, X_combined, labels, lda_coords)
            
            # Put plots into session for rendering on results or dashboard pages, or pass in context
            request.session['sil_score'] = round(sil_score, 4)
            request.session['db_score'] = round(db_score, 4)
            request.session['ch_score'] = round(ch_score, 4)
            request.session['plots'] = plots
            request.session['trained_dataset_name'] = selected_dataset.file_name
            
            messages.success(request, f"Model training completed successfully on dataset '{selected_dataset.file_name}'!")
            return redirect('clustering:results')

        except Exception as e:
            messages.error(request, f"Error occurred during training: {str(e)}")
            return redirect('clustering:train')

    return render(request, 'train.html', {'datasets': datasets})

@login_required
def view_results_view(request):
    """
    Renders the training dashboard metrics, plots, and evaluation reports.
    """
    # Fetch latest evaluation runs
    past_results = TrainingResult.objects.all().order_by('-training_date')
    
    # Retrieve active training values from session if present
    context = {
        'sil_score': request.session.get('sil_score'),
        'db_score': request.session.get('db_score'),
        'ch_score': request.session.get('ch_score'),
        'plots': request.session.get('plots', {}),
        'trained_dataset_name': request.session.get('trained_dataset_name'),
        'past_results': past_results,
    }
    
    return render(request, 'results.html', context)
