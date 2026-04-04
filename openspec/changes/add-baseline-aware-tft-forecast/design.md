# Design: Baseline-Aware TFT Forecast

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Data Flow                                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────────┐    ┌──────────────────┐                     │
│  │ actual_sales.xlsx │    │ baseline.xlsx    │                     │
│  │ (历史销量数据)     │    │ (2026 预测)      │                     │
│  └────────┬─────────┘    └────────┬─────────┘                     │
│           │                       │                                │
│           ▼                       ▼                                │
│  ┌──────────────────────────────────────────────┐                   │
│  │           Data Preparation                    │                   │
│  │  1. 按 item+customer+month 聚合销量            │                   │
│  │  2. baseline 宽表转长表                        │                   │
│  │  3. 合并训练数据                               │                   │
│  └────────────────────┬───────────────────────┘                   │
│                       │                                             │
│                       ▼                                             │
│  ┌──────────────────────────────────────────────┐                   │
│  │        Model Training                        │                   │
│  │  - EnhancedTFT (baseline as known cov)      │                   │
│  │  - SEQ_LEN=6, NUM_EPOCHS=50                 │                   │
│  └────────────────────┬───────────────────────┘                   │
│                       │                                             │
│                       ▼                                             │
│  ┌──────────────────────────────────────────────┐                   │
│  │       Prediction (Two-Tier)                 │                   │
│  │  Tier 1: TFT预测 (有历史数据的190组合)        │                   │
│  │  Tier 2: 纯baseline (无历史数据的75组合)      │                   │
│  └────────────────────┬───────────────────────┘                   │
│                       │                                             │
│                       ▼                                             │
│  ┌──────────────────────────────────────────────┐                   │
│  │           Output CSV                         │                   │
│  │  item, customer, year, month, quantity,      │                   │
│  │  method, baseline_qty                        │                   │
│  └──────────────────────────────────────────────┘                   │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

## Component Design

### 1. Data Preparation Module

#### 1.1 ActualSalesLoader

```python
class ActualSalesLoader:
    """Load and aggregate actual sales data."""
    
    def load(self, file_path: str) -> pd.DataFrame:
        """Load Excel, aggregate by item+customer+year+month."""
    
    def get_combos_with_history(self) -> set:
        """Return unique (item, customer) combinations that have history."""
```

**处理逻辑**:
1. 读取 Excel 文件
2. 按 `ORDERED_ITEM` + `CUSTOMER_NUMBER` + `YYYY` + `MM` 聚合 `SHIPPED_QUANTITY`
3. 返回长表格式: `item, customer, year, month, quantity`

#### 1.2 BaselineLoader

```python
class BaselineLoader:
    """Load and transform baseline forecast data."""
    
    def load(self, file_path: str) -> pd.DataFrame:
        """Load Excel, melt to long format."""
    
    def get_all_combos(self) -> set:
        """Return all (item, customer) combinations from baseline."""
```

**处理逻辑**:
1. 读取 Excel（列名是日期格式）
2. 宽表转长表: `item, customer, year, month, baseline_qty`
3. 年份固定为 2026

#### 1.3 DataMerger

```python
class DataMerger:
    """Merge actual sales with baseline data."""
    
    def merge(
        self,
        actual_df: pd.DataFrame,
        baseline_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Create training dataset with baseline as feature."""
    
    def classify_combos(self) -> tuple[set, set]:
        """Return (combos_with_history, combos_baseline_only)."""
```

**合并逻辑**:
1. 以 baseline 为基础（left join）
2. 匹配历史销量数据
3. 分类：有历史 vs 无历史

### 2. Model Enhancement

#### 2.1 Feature Columns

```python
FEATURE_COLS = [
    # Observed (historical)
    "quantity",           # 历史销量
    
    # Known covariates (future known)
    "month",              # 月份
    "quarter",            # 季度
    "is_peak_season",     # 旺季
    "is_low_season",      # 淡季
    "is_year_end",        # 年末
    "is_spring_festival", # 春节
    "baseline_qty",       # ← NEW: 用户提供的 baseline
]
```

#### 2.2 EnhancedTFT Model

**修改点**:
- 增加 `feature_size` 从 6 → 7（新增 baseline_qty）
- 修改 `feature_embedding` 层输入维度
- 其他保持不变

### 3. Prediction Pipeline

#### 3.1 Two-Tier Predictor

```python
class BaselineAwarePredictor:
    """Predict with baseline as known covariate."""
    
    def __init__(self, model, scalers, beta: float = 0.7):
        self.beta = beta  # TFT 权重
    
    def predict(self, data: pd.DataFrame) -> list[dict]:
        """
        Two-tier prediction:
        - Tier 1: TFT + baseline blend
        - Tier 2: Pure baseline
        """
```

**预测逻辑**:
```
For each (item, customer) in baseline:
    if has_history:
        # Tier 1: TFT 预测 + baseline 混合
        tft_pred = model.predict(...)
        final_pred = β × tft_pred + (1-β) × baseline
    else:
        # Tier 2: 纯 baseline
        final_pred = baseline
```

### 4. Output Generator

```python
def generate_output(
    predictions: list[dict],
    output_csv_path: str
) -> dict:
    """Generate final prediction CSV and summary."""
```

**输出 CSV 格式**:
| item | customer | year | month | quantity | method | baseline_qty |
|------|----------|------|-------|-----------|--------|--------------|
| WDD20E0AE5097 | HGZD1020 | 2026 | 4 | 123.5 | TFT_with_baseline | 100.0 |
| SPE16S0AE5148 | HGZD1020 | 2026 | 4 | 50.0 | baseline_only | 50.0 |

## API Integration

### View Changes

修改 `forecast/views.py`:
1. 上传页面支持**两个文件**上传（actual_sales + baseline）
2. 状态页面显示进度

### Model Changes

修改 `forecast/models.py`:
- `ForecastJob` 新增字段：
  - `baseline_file`: 上传的 baseline 文件
  - `has_baseline`: 布尔值，是否使用 baseline

## Testing Strategy

### Unit Tests

1. `test_actual_sales_loader.py` - 测试销量数据加载
2. `test_baseline_loader.py` - 测试 baseline 加载
3. `test_data_merger.py` - 测试数据合并
4. `test_model_enhancement.py` - 测试模型增强

### Integration Tests

1. `test_end_to_end.py` - 端到端测试（使用 sample 文件）

### Sample Data

- Input: `local-test-outside-docker/*.xlsx`
- Expected: 265 predictions (190 TFT + 75 baseline)

## Configuration

### Model Hyperparameters

```python
# 保持现有配置
SEQ_LEN = 6
NUM_EPOCHS = 50
BATCH_SIZE = 32
HIDDEN_SIZE = 64

# 新增配置
BASELINE_WEIGHT = 0.7  # β 值，TFT 预测权重
```

## Edge Cases

1. **部分历史数据**: item+customer 组合只有部分月份有数据 → 用可用的月份训练
2. **Baseline 为 0**: 某些月份 baseline 是 0 → 模型学习为 0 的趋势
3. **负数销量**: 清理负数销量数据（设为 0 或跳过）
4. **重复 item-customer**: 以最后一次上传为准

## Performance Considerations

- 数据加载：~10s（270 行 baseline + 14k 行 actual）
- 模型训练：~1min（50 epochs）
- 预测生成：~30s（265 组合 × 9 个月）
- 总时间：~2 分钟
