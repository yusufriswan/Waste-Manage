from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from .forms import DatasetUploadForm
from .models import Dataset
import pandas as pd

@login_required
def upload_dataset_view(request):
    if request.method == 'POST':
        form = DatasetUploadForm(request.POST, request.FILES)
        if form.is_valid():
            dataset_instance = form.save(commit=False)
            dataset_instance.uploaded_by = request.user
            dataset_instance.file_name = request.FILES['file_path'].name
            dataset_instance.save()
            
            # Simple validation check on uploaded CSV
            try:
                df = pd.read_csv(dataset_instance.file_path.path)
                
                # Check for empty dataframe
                if df.empty:
                    dataset_instance.delete()
                    messages.error(request, "Uploaded dataset CSV is empty.")
                    return redirect('dataset:upload')
                
                messages.success(request, f"Dataset '{dataset_instance.file_name}' uploaded successfully! Rows found: {len(df)}")
                return redirect('clustering:train')
            except Exception as e:
                # remove invalid model entry if error occurs
                dataset_instance.delete()
                messages.error(request, f"Invalid CSV file upload: {str(e)}")
                return redirect('dataset:upload')
        else:
            messages.error(request, "Please attach a valid file.")
    else:
        form = DatasetUploadForm()
    
    # Retrieve past uploads lists
    past_uploads = Dataset.objects.all().order_by('-upload_date')
    return render(request, 'upload.html', {'form': form, 'past_uploads': past_uploads})
