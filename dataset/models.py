from django.db import models
from django.contrib.auth.models import User

class Dataset(models.Model):
    dataset_id = models.BigAutoField(primary_key=True)
    file_name = models.CharField(max_length=255)
    file_path = models.FileField(upload_to='datasets/')
    upload_date = models.DateTimeField(auto_now_add=True)
    uploaded_by = models.ForeignKey(User, on_delete=models.CASCADE, related_name='datasets')

    def __str__(self):
        return f"{self.file_name} uploaded by {self.uploaded_by.username} on {self.upload_date.strftime('%Y-%m-%d')}"

    class Meta:
        db_table = 'Datasets'
