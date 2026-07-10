from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from dataset.models import Dataset
from clustering.models import TrainingResult
from prediction.models import Prediction
import pandas as pd
import json

def home_view(request):
    """
    Renders general portal landing page.
    """
    if request.user.is_authenticated:
        return redirect('dashboard:dashboard')
    return render(request, 'home.html')

@login_required
def dashboard_view(request):
    """
    Main system dashboard for admins and users.
    Role-based details:
      - Admin sees: system-wide metrics, upload list, registered users.
      - User sees: personalized prediction count, recent predictions list, system metrics.
    """
    # 1. Base counts
    total_datasets = Dataset.objects.count()
    total_trainings = TrainingResult.objects.count()
    total_predictions = Prediction.objects.count()
    total_users = User.objects.count()
    
    # 2. Compile statistics for recommendation categories
    # Cluster 0: Reduce, Cluster 1: Reuse, Cluster 2: Recycle, Cluster 3: Restore
    pred_qs = Prediction.objects.all()
    count_reduce = pred_qs.filter(cluster_result__icontains='Reduce').count()
    count_reuse = pred_qs.filter(cluster_result__icontains='Reuse').count()
    count_recycle = pred_qs.filter(cluster_result__icontains='Recycle').count()
    count_restore = pred_qs.filter(cluster_result__icontains='Restore').count()
    
    recommendation_stats = {
        'Reduce': count_reduce,
        'Reuse': count_reuse,
        'Recycle': count_recycle,
        'Restore': count_restore
    }
    
    # User specific data
    user_predictions = Prediction.objects.filter(user=request.user).order_by('-prediction_date')[:5]
    user_pred_count = Prediction.objects.filter(user=request.user).count()
    
    # Admin specific lists
    all_users = None
    all_datasets = None
    if request.user.is_staff or request.user.is_superuser:
        all_users = User.objects.all().order_by('-date_joined')
        all_datasets = Dataset.objects.all().order_by('-upload_date')
        
    context = {
        'total_datasets': total_datasets,
        'total_trainings': total_trainings,
        'total_predictions': total_predictions,
        'total_users': total_users,
        'recommendation_stats': json.dumps(recommendation_stats),
        'user_predictions': user_predictions,
        'user_pred_count': user_pred_count,
        'all_users': all_users,
        'all_datasets': all_datasets,
    }
    return render(request, 'dashboard.html', context)
