# TFT Baseline-Aware Sales Forecast Specification

## Overview

Enhance the TFT sales forecasting system to incorporate baseline predictions as known covariates, allowing the model to learn from business-provided baseline while maintaining accurate predictions.

## Data Specification

### Input Files

#### Actual Sales File (HGZ_actual_sales_sample.xlsx)

| Column | Description |
|--------|-------------|
| `ORDERED_ITEM` | Item code |
| `CUSTOMER_NUMBER` | Customer code |
| `YYYY` | Year (2024, 2025, 2026) |
| `MM` | Month (1-12) |
| `SHIPPED_QUANTITY` | Actual shipped quantity |

#### Baseline Forecast File (baseline_forecast_sample.xlsx)

| Column | Description |
|--------|-------------|
| `Item code` | Item code |
| `Customer code` | Customer code |
| `2026-04-01` ~ `2026-12-01` | Monthly baseline forecasts |
| `FCST TTL QTY` | Total forecast quantity |

### Data Merge Rules

1. **Key Mapping**:
   - `ORDERED_ITEM` ↔ `Item code`
   - `CUSTOMER_NUMBER` ↔ `Customer code`

2. **Training Data Construction**:
   ```
   For each (item, customer) in baseline:
     - Get historical data from actual_sales (if exists)
     - y column: actual shipped quantity
     - baseline column: 
       - 2024-2025: 0 or actual quantity
       - 2026 Q1: actual quantity (real data)
       - 2026 Q2-Q4: null (not in baseline file)
   ```

3. **Missing Data Handling**:
   - No historical data: Use pure baseline (75 combinations)
   - Has historical data: Use TFT + baseline hybrid (190 combinations)

## Model Specification

### EnhancedTFT Architecture

Add baseline as a known covariate feature:

```
Input Features:
- quantity: historical sales (observed)
- month, quarter: time features (known)
- is_peak_season, is_low_season: seasonal features (known)
- is_year_end, is_spring_festival: holiday features (known)
- baseline_qty: user-provided baseline (known) ← NEW
```

### Training Configuration

- Same architecture as current EnhancedTFT
- SEQ_LEN = 6 (use last 6 months to predict next)
- MIN_TRAINING_MONTHS = 6
- Baseline column marked as known_covariate

### Prediction Strategy

```
Two-tier prediction:

Tier 1 - Has History (190 combos):
  - Train TFT model on historical data
  - Predict with baseline as known covariate
  - Output: TFT prediction

Tier 2 - No History (75 combos):
  - Directly use baseline forecast value
  - No TFT model needed
```

## Output Specification

### Prediction Output

CSV with columns:
- `item`: Item code
- `customer`: Customer code  
- `year`: 2026
- `month`: 4-12
- `quantity`: Predicted quantity
- `method`: "TFT_with_baseline" or "baseline_only"
- `baseline_qty`: Original baseline value

### Summary Statistics

- Total predictions: 265 item-customer combinations
- TFT predictions: 190
- Baseline-only predictions: 75

## Sample File Paths

For testing:
- Actual sales: `local-test-outside-docker/HGZ_actual_sales_sample.xlsx`
- Baseline: `local-test-outside-docker/baseline_forecast_sample.xlsx`

## Implementation Phases

1. **Data Preparation Phase**
   - Read and parse both Excel files
   - Merge data by item+customer key
   - Construct training dataset

2. **Model Enhancement Phase**
   - Add baseline column to feature set
   - Modify model to accept known covariates

3. **Training Phase**
   - Train on historical data with baseline
   - Validate model performance

4. **Prediction Phase**
   - Tier 1: TFT predictions for combos with history
   - Tier 2: Baseline values for new combos

5. **Output Phase**
   - Generate final predictions CSV
   - Include method classification for transparency
