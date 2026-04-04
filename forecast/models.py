from django.db import models
from uuid import uuid4
import json


def upload_to(instance, filename):
    ext = filename.rsplit(".", 1)[-1]
    return f"uploads/{uuid4().hex[:8]}.{ext}"


def baseline_upload_to(instance, filename):
    ext = filename.rsplit(".", 1)[-1]
    return f"uploads/baseline_{uuid4().hex[:8]}.{ext}"


class ForecastJob(models.Model):
    STATUS_CHOICES = [
        ("pending", "Pending"),
        ("processing", "Processing"),
        ("completed", "Completed"),
        ("failed", "Failed"),
    ]

    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    file = models.FileField(upload_to=upload_to)
    baseline_file = models.FileField(
        upload_to=baseline_upload_to, null=True, blank=True
    )
    original_filename = models.CharField(max_length=255)
    baseline_filename = models.CharField(max_length=255, default="", blank=True)
    baseline_weight = models.FloatField(default=0.7)
    predict_months = models.IntegerField(default=9)  # 6, 9, or 12
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="pending")
    progress = models.IntegerField(default=0)  # 0-100
    message = models.TextField(default="", blank=True)
    result_csv = models.FileField(upload_to="results/", null=True, blank=True)
    result_wide_csv = models.FileField(upload_to="results/", null=True, blank=True)
    result_baseline_csv = models.FileField(upload_to="results/", null=True, blank=True)
    summary_json = models.TextField(default="", blank=True)
    training_log = models.TextField(default="", blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.original_filename} - {self.status}"

    @property
    def summary(self):
        if self.summary_json:
            return json.loads(self.summary_json)
        return {}
