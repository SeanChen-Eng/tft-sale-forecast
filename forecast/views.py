import io
import json
import logging
import os
import threading
from logging.handlers import MemoryHandler

from django.conf import settings
from django.core.cache import cache
from django.http import FileResponse, JsonResponse
from django.shortcuts import render, redirect, get_object_or_404
from django.utils import timezone

from .forms import UploadForm
from .models import ForecastJob
from .services.predictor import run_prediction
from .services.baseline_predictor import run_baseline_prediction


def index(request):
    """Main page with upload form."""
    form = UploadForm()
    recent_jobs = ForecastJob.objects.filter(status="completed")[:5]
    return render(
        request,
        "forecast/index.html",
        {"form": form, "recent_jobs": recent_jobs},
    )


def upload(request):
    """Handle file upload and start prediction job."""
    if request.method != "POST":
        return redirect("forecast:index")

    form = UploadForm(request.POST, request.FILES)
    if not form.is_valid():
        return render(
            request,
            "forecast/index.html",
            {
                "form": form,
                "recent_jobs": ForecastJob.objects.filter(status="completed")[:5],
            },
        )

    job = form.save()
    job.original_filename = request.FILES["file"].name

    baseline_weight = form.cleaned_data.get("baseline_weight")
    if baseline_weight:
        job.baseline_weight = float(baseline_weight)

    job.status = "processing"
    job.progress = 0
    job.save()

    # Run prediction in background thread
    t = threading.Thread(target=_run_job, args=(job.id,), daemon=True)
    t.start()

    return redirect("forecast:job_status", job_id=job.id)


def _run_job(job_id):
    job = get_object_or_404(ForecastJob, id=job_id)
    file_path = job.file.path
    output_dir = os.path.join(settings.MEDIA_ROOT, "results", str(job.id))

    log_buffer = io.StringIO()
    handler = logging.StreamHandler(log_buffer)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )

    service_logger = logging.getLogger("forecast.services")
    original_level = service_logger.level
    service_logger.setLevel(logging.INFO)
    service_logger.addHandler(handler)

    try:
        if job.baseline_file:
            csv_path, wide_csv_path, baseline_csv_path, summary = (
                run_baseline_prediction(
                    job_id=str(job_id),
                    actual_file_path=file_path,
                    baseline_file_path=job.baseline_file.path,
                    predict_months=job.predict_months,
                    output_dir=output_dir,
                    baseline_weight=job.baseline_weight or 0.7,
                )
            )
        else:
            csv_path, wide_csv_path, summary = run_prediction(
                job_id=str(job_id),
                file_path=file_path,
                predict_months=job.predict_months,
                output_dir=output_dir,
            )

        with open(csv_path, "rb") as f:
            job.result_csv.save(f"{job.id}_forecast.csv", f)

        with open(wide_csv_path, "rb") as f:
            job.result_wide_csv.save(f"{job.id}_forecast_wide.csv", f)

        if job.baseline_file and "baseline_csv_path" in locals():
            with open(baseline_csv_path, "rb") as f:
                job.result_baseline_csv.save(f"{job.id}_forecast_vs_baseline.csv", f)

        job.status = "completed"
        job.message = "Forecast completed successfully."
        job.completed_at = timezone.now()
        job.summary_json = json.dumps(summary, default=str)

    except Exception as e:
        job.status = "failed"
        job.message = str(e)
        job.summary_json = json.dumps({"error": str(e)})
        log_buffer.write(f"\n[ERROR] {str(e)}")

    finally:
        service_logger.removeHandler(handler)
        service_logger.setLevel(original_level)
        job.training_log = log_buffer.getvalue()
        log_buffer.close()

    job.progress = 100
    job.save()


def job_status(request, job_id):
    """Return job progress (JSON) or show status page."""
    job = get_object_or_404(ForecastJob, id=job_id)

    if request.headers.get("x-requested-with") == "XMLHttpRequest":
        # AJAX polling - return JSON
        progress_data = cache.get(f"job_progress_{job_id}", {})
        return JsonResponse(
            {
                "status": job.status,
                "progress": job.progress or progress_data.get("progress", 0),
                "message": progress_data.get("message", ""),
                "is_complete": job.status in ("completed", "failed"),
            }
        )

    return render(request, "forecast/status.html", {"job": job})


def result(request, job_id):
    """Show prediction results page."""
    job = get_object_or_404(ForecastJob, id=job_id)
    return render(
        request,
        "forecast/result.html",
        {"job": job, "summary": job.summary},
    )


def download(request, job_id, file_type):
    """Download result files."""
    job = get_object_or_404(ForecastJob, id=job_id)

    if file_type == "csv" and job.result_csv:
        return FileResponse(
            job.result_csv.open("rb"),
            as_attachment=True,
            filename=f"forecast_{job.original_filename}.csv",
        )
    elif file_type == "wide_csv" and job.result_wide_csv:
        return FileResponse(
            job.result_wide_csv.open("rb"),
            as_attachment=True,
            filename=f"forecast_wide_{job.original_filename}.csv",
        )
    elif file_type == "baseline_csv" and job.result_baseline_csv:
        return FileResponse(
            job.result_baseline_csv.open("rb"),
            as_attachment=True,
            filename=f"forecast_vs_baseline_{job.original_filename}.csv",
        )

    return redirect("forecast:result", job_id=job_id)


def repredict(request, job_id):
    job = get_object_or_404(ForecastJob, id=job_id)

    if request.method == "POST":
        baseline_weight = request.POST.get("baseline_weight")
        if baseline_weight:
            job.baseline_weight = float(baseline_weight)
            job.status = "processing"
            job.progress = 0
            job.message = ""
            job.training_log = ""
            job.save()

            t = threading.Thread(target=_run_job, args=(job.id,), daemon=True)
            t.start()

    return redirect("forecast:job_status", job_id=job.id)


def download_log(request, job_id):
    job = get_object_or_404(ForecastJob, id=job_id)

    if not job.training_log:
        return redirect("forecast:result", job_id=job_id)

    md_content = f"""# Training Log - {job.original_filename}

**Job ID:** {job.id}
**Date:** {job.created_at}
**Status:** {job.status}

---

```
{job.training_log}
```
"""

    from django.http import HttpResponse

    response = HttpResponse(md_content, content_type="text/markdown; charset=utf-8")
    response["Content-Disposition"] = f'attachment; filename="training_log_{job.id}.md"'
    return response
