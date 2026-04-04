from django.urls import path

from . import views

app_name = "forecast"

urlpatterns = [
    path("", views.index, name="index"),
    path("upload/", views.upload, name="upload"),
    path("status/<uuid:job_id>/", views.job_status, name="job_status"),
    path("result/<uuid:job_id>/", views.result, name="result"),
    path("download/<uuid:job_id>/<str:file_type>/", views.download, name="download"),
    path("download_log/<uuid:job_id>/", views.download_log, name="download_log"),
    path("repredict/<uuid:job_id>/", views.repredict, name="repredict"),
]
