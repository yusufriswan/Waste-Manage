from django.db import models
from django.contrib.auth.models import User

class Prediction(models.Model):
    prediction_id = models.BigAutoField(primary_key=True)
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='predictions')
    waste_type = models.CharField(max_length=100)
    
    # Input attributes for reference (optional but great for engineering project records)
    weight = models.FloatField(null=True, blank=True)
    moisture_content = models.FloatField(null=True, blank=True)
    toxicity_level = models.FloatField(null=True, blank=True)
    recyclability_score = models.FloatField(null=True, blank=True)
    processing_cost = models.FloatField(null=True, blank=True)
    recovery_rate = models.FloatField(null=True, blank=True)
    material_category = models.CharField(max_length=100, null=True, blank=True)
    
    cluster_result = models.CharField(max_length=50) # e.g. "Cluster 0 (Reduce)"
    recommendation = models.TextField()
    prediction_date = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Prediction {self.prediction_id} for {self.user.username}: {self.waste_type} -> {self.cluster_result}"

    class Meta:
        db_table = 'Predictions'
        ordering = ['-prediction_date']
