from django.db import models
from dataset.models import Dataset

class TrainingResult(models.Model):
    result_id = models.BigAutoField(primary_key=True)
    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE, related_name='results')
    silhouette_score = models.FloatField()
    davies_bouldin_score = models.FloatField()
    calinski_harabasz_score = models.FloatField()
    training_date = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Result {self.result_id} for Dataset {self.dataset.file_name} on {self.training_date.strftime('%Y-%m-%d')}"

    class Meta:
        db_table = 'Training_Results'
