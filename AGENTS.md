# AGENTS.md - TFT Sale Forecast Project

## Project Overview

Django-based sales forecasting application using Temporal Fusion Transformer (TFT) for
item+customer level monthly sales predictions. Features file upload, background job processing,
and result visualization.

## Project Structure

```
tft-sale-forecast/
├── app/                    # Django project settings
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── forecast/               # Main Django app
│   ├── models.py           # ForecastJob model
│   ├── views.py            # Upload, status, download, repredict views
│   ├── forms.py            # UploadForm with baseline_weight
│   ├── urls.py             # App routing
│   ├── templatetags/       # Custom template filters
│   │   ├── __init__.py
│   │   └── custom_filters.py
│   └── services/
│       ├── predictor.py    # ML prediction service (PyTorch)
│       ├── data_loader.py  # Actual & baseline data loading
│       └── baseline_predictor.py  # TFT + baseline blending
├── openspec/               # OpenSpec change documentation
│   └── changes/
│       └── add-baseline-aware-tft-forecast/
├── manage.py
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## Commands

### Run Development Server

```bash
python manage.py runserver
```

### Run Tests

```bash
# Run all tests
python manage.py test

# Run specific test file
python manage.py test forecast.tests

# Run specific test class
python manage.py test forecast.tests.ForecastJobTests

# Run single test method
python manage.py test forecast.tests.ForecastJobTests.test_job_creation
```

### Linting (using ruff)

```bash
# Install ruff
pip install ruff

# Lint all Python files
ruff check .

# Fix auto-fixable issues
ruff check . --fix

# Format code
ruff format .
```

### Django Management

```bash
# Create migrations
python manage.py makemigrations

# Apply migrations
python manage.py migrate

# Create superuser
python manage.py createsuperuser

# Check configuration
python manage.py check
```

### Docker

```bash
# Build and run
docker-compose up --build

# Run in background
docker-compose up -d

# View logs
docker-compose logs -f
```

## Code Style Guidelines

### Imports

- Use absolute imports within the project
- Order: standard library → third-party → Django → local apps
- Group with blank lines between sections
- Maximum line length: 100 characters

```python
# Good
import os
import json
from datetime import datetime

import pandas as pd
import numpy as np
import torch

from django.conf import settings
from django.http import JsonResponse

from forecast.models import ForecastJob
from forecast.forms import UploadForm
```

### Naming Conventions

- **Classes**: `PascalCase` (e.g., `ForecastJob`, `EnhancedTFT`)
- **Functions/variables**: `snake_case` (e.g., `run_prediction`, `calculate_trend_factor`)
- **Constants**: `UPPER_SNAKE_CASE` (e.g., `SEQ_LEN`, `BATCH_SIZE`)
- **Django model fields**: `snake_case` (e.g., `predict_months`, `result_csv`)
- **Boolean variables**: prefix with `is_`, `has_`, `should_` (e.g., `is_complete`, `has_error`)

### Type Hints

- Use type hints for function arguments and return values
- Use `Optional` for nullable arguments
- Avoid `Any` when possible

```python
# Good
def run_prediction(
    job_id: str,
    file_path: str,
    predict_months: int,
    output_dir: str,
) -> tuple[str, str, dict]:

def calculate_trend_factor(
    df_monthly: pd.DataFrame,
    df_2026_q1_monthly: pd.DataFrame,
) -> dict[tuple[str, str], float]:
```

### Error Handling

- Use specific exception types
- Provide meaningful error messages
- Log errors appropriately with context
- Return user-friendly messages in API responses

```python
# Good
try:
    csv_path, wide_csv_path, summary = run_prediction(...)
except ValueError as e:
    job.status = "failed"
    job.message = str(e)
    job.save()
    logger.error(f"Prediction failed for job {job_id}: {e}")
except Exception as e:
    job.status = "failed"
    job.message = "An unexpected error occurred"
    logger.exception(f"Unexpected error in job {job_id}")
```

### Django Best Practices

- Use `get_object_or_404` for single object retrieval
- Use Django ORM's `select_related`/`prefetch_related` for performance
- Keep business logic in services (not views)
- Use Django forms for validation
- Store settings in `settings.py`, not hardcoded

### Code Organization

- Maximum function length: 50 lines (split if longer)
- Maximum class length: 200 lines
- One class per file for Django models
- Group related functions in services modules
- Use clear docstrings for public APIs

### Strings

- Use f-strings for simple interpolation
- Use `.format()` or template strings for complex cases
- Use double quotes for user-facing strings
- Use single quotes for internal strings

### Comments

- Explain _why_, not _what_
- Keep comments updated with code changes
- Use inline comments sparingly
- Document complex business logic

```python
# Good: explains why
# Use recent Q1 trend factor to capture seasonal shifts
# Cap at [0.5, 2.0] to avoid extreme predictions
trend_factor = max(0.5, min(2.0, trend_factor))
```

### Logging

- Use `logging` module, not print statements
- Use appropriate log levels: DEBUG, INFO, WARNING, ERROR
- Include context in log messages

```python
logger = logging.getLogger(__name__)

logger.info(f"Starting prediction for job {job_id}")
logger.error(f"Failed to process {file_path}: {e}")
```

### ML Code Specific

- Set random seeds for reproducibility
- Use device abstraction (CPU/GPU)
- Include progress updates for long-running tasks
- Handle empty/invalid data gracefully
- Document model configuration constants

## Configuration

### Environment Variables

Create `.env` file for local development:

```
DEBUG=1
SECRET_KEY=your-secret-key
ALLOWED_HOSTS=localhost,127.0.0.1
```

### Database

- Development: SQLite (default in settings)
- Production: Configure PostgreSQL in `settings.py`

## Common Tasks

### Adding a New Model

1. Create model in `forecast/models.py`
2. Run `python manage.py makemigrations`
3. Run `python manage.py migrate`
4. Add to `INSTALLED_APPS` if new app

### Adding a New API Endpoint

1. Add view in `forecast/views.py`
2. Add URL pattern in `forecast/urls.py`
3. Include app URLs in `app/urls.py`

### Running Prediction Manually

```python
from forecast.services.predictor import run_prediction
import os

csv_path, wide_csv_path, summary = run_prediction(
    job_id="test-123",
    file_path="/path/to/sales.xlsx",
    predict_months=9,
    output_dir="/tmp/output",
)
```

### Running Baseline-Aware Prediction

```python
from forecast.services.baseline_predictor import run_prediction_with_baseline

csv_path, baseline_csv_path, summary = run_prediction_with_baseline(
    job_id="test-123",
    actual_file="/path/to/actual_sales.xlsx",
    baseline_file="/path/to/baseline.xlsx",
    predict_months=9,
    baseline_weight=0.7,
    output_dir="/tmp/output",
)
```

## OpenSpec Workflow

This project uses OpenSpec for change documentation and tracking.

### Commands

```bash
# Enter explore mode - think through ideas before implementation
openspec explore add-baseline-aware-tft-forecast

# Propose a new change - generates spec.md, design.md, tasks.md
openspec propose add-baseline-aware-tft-forecast

# Apply tasks from a change
openspec apply add-baseline-aware-tft-forecast

# Archive a completed change
openspec archive add-baseline-aware-tft-forecast
```

### OpenSpec Structure

Each change has its own directory under `openspec/changes/<change-name>/`:
- `spec.md` - Specification document
- `design.md` - Design decisions and rationale
- `tasks.md` - Task list for implementation

## New Features

### Baseline-Aware TFT Forecasting

The system now supports using baseline forecasts as a known covariate feature:

1. **Upload**: User uploads actual sales file (2024-2025 + 2026 Q1) and baseline forecast file (2026 Q2-Q4)
2. **Weight Selection**: User selects blending coefficient β (0.3 to 1.0)
3. **Training**: Model trains on historical actual sales only
4. **Prediction**: During prediction, baseline values are used as covariates
5. **Blending**: Final prediction = β × TFT_pred + (1-β) × baseline

### Result Comparison

The system generates two CSV files:
- `forecast.csv` - Item+Customer+Month predictions
- `forecast_vs_baseline.csv` - Comparison between TFT and baseline predictions

### Re-predict Feature

Users can re-run predictions with different baseline weights without re-uploading files.

### Template Filters

Custom filters available in templates:
- `abs` - Absolute value
- `subtract` - Subtraction
- `multiply` - Multiplication  
- `divide` - Division with safe handling
- `get_item` - Get dictionary item by key
- `sum_values` - Sum values in a dictionary
