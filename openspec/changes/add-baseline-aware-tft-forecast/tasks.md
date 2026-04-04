# Tasks: Baseline-Aware TFT Forecast Implementation

## Phase 1: Data Preparation

### Task 1.1: Create ActualSalesLoader
- **File**: `forecast/services/data_loader.py`
- **Description**: 读取并聚合实际销量数据
- **Dependencies**: None
- **Acceptance**:
  - [ ] 读取 HGZ_actual_sales_sample.xlsx
  - [ ] 按 item+customer+year+month 聚合销量
  - [ ] 返回 DataFrame with columns: item, customer, year, month, quantity

### Task 1.2: Create BaselineLoader  
- **File**: `forecast/services/data_loader.py`
- **Description**: 读取并转换 baseline 预测数据
- **Dependencies**: None
- **Acceptance**:
  - [ ] 读取 baseline_forecast_sample.xlsx
  - [ ] 宽表转长表
  - [ ] 返回 DataFrame with columns: item, customer, year, month, baseline_qty

### Task 1.3: Create DataMerger
- **File**: `forecast/services/data_loader.py`
- **Description**: 合并 actual 和 baseline 数据
- **Dependencies**: 1.1, 1.2
- **Acceptance**:
  - [ ] 匹配 item+customer 组合
  - [ ] 分类：有历史数据 vs 无历史数据
  - [ ] 输出训练数据和待预测列表

### Task 1.4: Test Data Loading
- **File**: `forecast/tests/test_data_loader.py`
- **Description**: 测试数据加载模块
- **Dependencies**: 1.1, 1.2, 1.3
- **Acceptance**:
  - [ ] 测试 ActualSalesLoader
  - [ ] 测试 BaselineLoader
  - [ ] 测试 DataMerger
  - [ ] 使用 sample 文件验证

---

## Phase 2: Model Enhancement

### Task 2.1: Update EnhancedTFT Model
- **File**: `forecast/services/predictor.py`
- **Description**: 修改模型以支持 baseline 特征
- **Dependencies**: None
- **Acceptance**:
  - [ ] 增加 baseline_qty 作为输入特征
  - [ ] 修改 feature_embedding 层维度 (6 → 7)
  - [ ] 保持向后兼容（不破坏现有功能）

### Task 2.2: Add Baseline Feature Engineering
- **File**: `forecast/services/predictor.py`
- **Description**: 添加 baseline 特征处理逻辑
- **Dependencies**: 2.1
- **Acceptance**:
  - [ ] 在 prepare_sequences 中包含 baseline_qty
  - [ ] 使用 StandardScaler 标准化 baseline
  - [ ] 处理缺失值

---

## Phase 3: Prediction Pipeline

### Task 3.1: Create Two-Tier Predictor
- **File**: `forecast/services/predictor.py`
- **Description**: 实现分层预测逻辑
- **Dependencies**: 2.1, 2.2, Phase 1
- **Acceptance**:
  - [ ] 有历史数据：用 TFT + baseline 混合预测
  - [ ] 无历史数据：直接用 baseline 值
  - [ ] 可配置 β 权重（默认 0.7）

### Task 3.2: Update Prediction Entry Point
- **File**: `forecast/services/predictor.py`
- **Description**: 修改 run_prediction 函数签名
- **Dependencies**: 3.1
- **Acceptance**:
  - [ ] 支持 baseline_file_path 参数
  - [ ] 加载并处理 baseline 数据
  - [ ] 返回两种预测结果

### Task 3.3: Generate Output with Method Flag
- **File**: `forecast/services/predictor.py`
- **Description**: 输出包含方法标识的结果
- **Dependencies**: 3.2
- **Acceptance**:
  - [ ] CSV 包含 method 列：TFT_with_baseline / baseline_only
  - [ ] 包含 baseline_qty 列供对比

---

## Phase 4: Django Integration

### Task 4.1: Update Upload Form
- **File**: `forecast/forms.py`
- **Description**: 支持两个文件上传
- **Dependencies**: None
- **Acceptance**:
  - [ ] 添加 actual_sales 字段
  - [ ] 添加 baseline 字段
  - [ ] 添加文件验证（xlsx 格式）

### Task 4.2: Update Views
- **File**: `forecast/views.py`
- **Description**: 处理双文件上传
- **Dependencies**: 4.1
- **Acceptance**:
  - [ ] upload view 处理两个文件
  - [ ] 传递 baseline 数据到预测服务
  - [ ] 错误处理

### Task 4.3: Update ForecastJob Model
- **File**: `forecast/models.py`
- **Description**: 添加 baseline 相关字段
- **Dependencies**: None
- **Acceptance**:
  - [ ] 新增 baseline_file 字段
  - [ ] 新增 method 字段

### Task 4.4: Update Templates
- **File**: `forecast/templates/`
- **Description**: 更新上传和结果页面
- **Dependencies**: 4.2
- - [ ] 上传页面支持两个文件
- [ ] 结果页面显示预测方法

---

## Phase 5: Testing & Validation

### Task 5.1: End-to-End Test
- **File**: `forecast/tests/test_integration.py`
- **Description**: 使用 sample 文件测试
- **Dependencies**: Phase 1-4
- **Acceptance**:
  - [ ] 上传两个 sample 文件
  - [ ] 生成预测结果
  - [ ] 验证输出格式
  - [ ] 验证 265 预测（190 TFT + 75 baseline）

### Task 5.2: Compare with Baseline
- **File**: 临时脚本
- **Description**: 对比 TFT 和 baseline 差异
- **Dependencies**: 5.1
- **Acceptance**:
  - [ ] 计算平均差异
  - [ ] 可视化对比

---

## Implementation Order

```
Phase 1 (Data)     → Phase 2 (Model)    → Phase 3 (Predict) → Phase 4 (Django) → Phase 5 (Test)
Task 1.1 ─┐
Task 1.2 ─┼─→ Task 1.4 ─→ Task 2.1 ──→ Task 3.1 ───→ Task 4.1 ────→ Task 5.1 ──→ Done
Task 1.3 ─┘                       Task 2.2 ──→ Task 3.2 ───→ Task 4.2 ───→ Task 5.2
                                 Task 3.3 ──→ Task 4.3 ───→ Task 4.4
```

## Notes

- Beta (β) 权重默认值设为 0.7，可通过配置调整
- 优先实现 Phase 1-3（核心预测逻辑）
- Phase 4-5 可在后续迭代中完成
