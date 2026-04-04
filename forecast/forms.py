from django import forms
from .models import ForecastJob


PREDICT_MONTHS_CHOICES = [(i, f"{i} Months") for i in range(1, 13)]

BASELINE_WEIGHT_CHOICES = [
    (0.3, "30% TFT + 70% Baseline"),
    (0.5, "50% TFT + 50% Baseline"),
    (0.7, "70% TFT + 30% Baseline (Default)"),
    (0.8, "80% TFT + 20% Baseline"),
    (1.0, "100% TFT (No Baseline)"),
]


class UploadForm(forms.ModelForm):
    predict_months = forms.ChoiceField(
        choices=PREDICT_MONTHS_CHOICES,
        widget=forms.Select(attrs={"class": "month-select"}),
        initial=9,
        label="Prediction Period (Months)",
    )
    baseline_weight = forms.ChoiceField(
        choices=BASELINE_WEIGHT_CHOICES,
        widget=forms.Select(attrs={"class": "weight-select"}),
        initial=0.7,
        label="TFT / Baseline Weight",
    )
    file = forms.FileField(
        required=True,
        label="Actual Sales Data (Excel)",
        widget=forms.FileInput(attrs={"class": "file-input", "accept": ".xlsx,.xls"}),
    )
    baseline_file = forms.FileField(
        required=False,
        label="Baseline Forecast (Excel, optional)",
        widget=forms.FileInput(attrs={"class": "file-input", "accept": ".xlsx,.xls"}),
    )

    class Meta:
        model = ForecastJob
        fields = ["file"]

    def save(self, commit=True):
        instance = super().save(commit=False)
        instance.predict_months = int(self.cleaned_data.get("predict_months", 9))

        baseline_file = self.cleaned_data.get("baseline_file")
        if baseline_file:
            instance.baseline_file = baseline_file
            instance.baseline_filename = baseline_file.name

        baseline_weight = self.cleaned_data.get("baseline_weight")
        if baseline_weight:
            instance.baseline_weight = float(baseline_weight)

        if commit:
            instance.save()
        return instance
