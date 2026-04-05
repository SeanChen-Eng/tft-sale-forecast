"""
Sales Forecast Predictor Service

Based on TFT (Temporal Fusion Transformer) approach for Item+Customer level
monthly sales prediction with recent trend smoothing.
"""

import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from django.core.cache import cache


# ==================== Model Config ====================
MIN_TRAINING_MONTHS = 6
SEQ_LEN = 6
NUM_EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
HIDDEN_SIZE = 64
NUM_HEADS = 4
DROPOUT = 0.1

USE_RECENT_TREND = True
TREND_SMOOTHING_FACTOR = 0.3

USE_BASELINE = True
BASELINE_WEIGHT = 0.7


class TimeSeriesDataset(Dataset):
    def __init__(self, sequences, features, targets, weights=None):
        self.sequences = sequences
        self.features = features
        self.targets = targets
        self.weights = weights if weights is not None else torch.ones(len(targets))

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        if self.weights is not None:
            return self.sequences[idx], self.features[idx], self.targets[idx], self.weights[idx]
        return self.sequences[idx], self.features[idx], self.targets[idx], 1.0


class EnhancedTFT(nn.Module):
    def __init__(
        self, input_size=1, feature_size=7, hidden_size=64, num_heads=4, dropout=0.1
    ):
        super(EnhancedTFT, self).__init__()
        self.feature_size = feature_size
        self.quantity_embedding = nn.Linear(input_size, hidden_size)
        self.feature_embedding = nn.Linear(feature_size, hidden_size)
        self.lstm = nn.LSTM(hidden_size * 2, hidden_size, batch_first=True)
        self.attention = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc2 = nn.Linear(hidden_size // 2, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, quantities, features):
        qty_embed = self.quantity_embedding(quantities)
        feat_embed = self.feature_embedding(features)
        x = torch.cat([qty_embed, feat_embed], dim=-1)
        lstm_out, _ = self.lstm(x)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        last_output = attn_out[:, -1, :]
        out = self.fc1(last_output)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out.squeeze(-1)


def add_time_features(df):
    df["quarter"] = (df["month"] - 1) // 3 + 1
    df["is_peak_season"] = df["month"].isin([9, 10, 11, 12]).astype(int)
    df["is_low_season"] = df["month"].isin([1, 2, 3]).astype(int)
    df["is_year_end"] = df["month"].isin([11, 12]).astype(int)
    df["is_spring_festival"] = df["month"].isin([2, 3]).astype(int)
    df["month_period"] = 1
    if "baseline_qty" not in df.columns:
        df["baseline_qty"] = 0.0

    # Add sparse_item feature: 1 if combo has many zero-sales months
    if "item" in df.columns and "customer" in df.columns:
        # Calculate non-zero ratio for each combo
        combo_stats = df.groupby(["item", "customer"]).agg(
            nonzero_ratio=("quantity", lambda x: (x > 0).sum() / len(x))
        ).reset_index()
        # Mark as sparse if less than 50% months have sales > 0
        combo_stats["sparse_item"] = (combo_stats["nonzero_ratio"] < 0.5).astype(int)
        # Merge back to main df
        df = df.merge(
            combo_stats[["item", "customer", "sparse_item"]],
            on=["item", "customer"],
            how="left"
        )
        df["sparse_item"] = df["sparse_item"].fillna(0).astype(int)
    else:
        df["sparse_item"] = 0

    # Add YoY (Year-over-Year) growth rate feature
    # yoy_growth_rate = (current_month - same_month_last_year) / max(same_month_last_year, 1)
    if "item" in df.columns and "customer" in df.columns and "year" in df.columns:
        df = df.sort_values(["item", "customer", "year", "month"])
        
        # Create lookup for last year's same month quantity
        yoy_values = []
        for _, row in df.iterrows():
            item, customer, year, month = row["item"], row["customer"], row["year"], row["month"]
            last_year_data = df[
                (df["item"] == item) & 
                (df["customer"] == customer) & 
                (df["year"] == year - 1) & 
                (df["month"] == month)
            ]
            if len(last_year_data) > 0:
                last_year_qty = last_year_data["quantity"].values[0]
                current_qty = row["quantity"]
                if last_year_qty > 0:
                    yoy_rate = (current_qty - last_year_qty) / last_year_qty
                else:
                    # No sales last year, but has sales this year -> growth indicator
                    yoy_rate = 1.0 if current_qty > 0 else 0.0
            else:
                # No data from last year
                yoy_rate = 0.0
            yoy_values.append(yoy_rate)
        
        df["yoy_growth_rate"] = yoy_values
        # Clip extreme values to [-2, 2] for stability
        df["yoy_growth_rate"] = df["yoy_growth_rate"].clip(-2, 2)
    else:
        df["yoy_growth_rate"] = 0.0

    return df


def calculate_trend_factor(df_monthly, df_2026_q1_monthly):
    trend_factors = {}
    for item in df_monthly["item"].unique():
        for customer in df_monthly[df_monthly["item"] == item]["customer"].unique():
            hist_q1 = df_monthly[
                (df_monthly["item"] == item)
                & (df_monthly["customer"] == customer)
                & (df_monthly["month"].isin([1, 2, 3]))
            ]["quantity"].mean()

            recent_q1 = df_2026_q1_monthly[
                (df_2026_q1_monthly["item"] == item)
                & (df_2026_q1_monthly["customer"] == customer)
            ]["quantity"].mean()

            if pd.notna(hist_q1) and pd.notna(recent_q1) and hist_q1 > 0:
                trend_factor = recent_q1 / hist_q1
                trend_factor = max(0.5, min(2.0, trend_factor))
                trend_factors[(item, customer)] = trend_factor
    return trend_factors


# Feature columns for training (without baseline - TFT learns real patterns)
TRAIN_FEATURE_COLS = [
    "month",
    "quarter",
    "is_peak_season",
    "is_low_season",
    "is_year_end",
    "is_spring_festival",
    "sparse_item",
    "yoy_growth_rate",
]

# Feature columns for baseline-aware prediction (includes baseline for reference)
BASELINE_FEATURE_COLS = [
    "month",
    "quarter",
    "is_peak_season",
    "is_low_season",
    "is_year_end",
    "is_spring_festival",
    "baseline_qty",
    "sparse_item",
    "yoy_growth_rate",
]

# Sparse sequence weight multiplier in loss function
SPARSE_WEIGHT_MULTIPLIER = 2.0


def prepare_sequences(df_monthly, sufficient_combos, seq_len=6, feature_cols=None):
    if feature_cols is None:
        feature_cols = BASELINE_FEATURE_COLS
    sequences, features, targets, combo_info, weights = [], [], [], [], []
    for _, row in sufficient_combos.iterrows():
        item, customer = row["item"], row["customer"]
        combo_data = df_monthly[
            (df_monthly["item"] == item) & (df_monthly["customer"] == customer)
        ].sort_values(["year", "month"])
        quantities = combo_data["quantity"].values
        feat_matrix = combo_data[feature_cols].values
        
        # Get sparse_item flag for this combo (use last value as it's constant per combo)
        sparse_item = combo_data["sparse_item"].iloc[-1] if "sparse_item" in combo_data.columns else 0
        
        for i in range(len(quantities) - seq_len):
            sequences.append(quantities[i : i + seq_len])
            features.append(feat_matrix[i : i + seq_len])
            targets.append(quantities[i + seq_len])
            combo_info.append((item, customer))
            
            # Weight: higher for sparse sequences to help model learn them better
            weight = 1.0 + SPARSE_WEIGHT_MULTIPLIER * sparse_item
            weights.append(weight)
            
    return (
        np.array(sequences),
        np.array(features),
        np.array(targets),
        combo_info,
        np.array(weights),
    )


def update_progress(job_id, progress, message=""):
    cache.set(
        f"job_progress_{job_id}",
        {"progress": progress, "message": message},
        timeout=3600,
    )


def run_prediction(
    job_id, file_path, predict_months, output_dir, baseline_file_path=None
):
    """
    Main prediction entry point.
    predict_months: number of months to predict from current date
    baseline_file_path: optional path to baseline forecast Excel file
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_cols = (
        BASELINE_FEATURE_COLS
        if baseline_file_path
        else [
            "month",
            "quarter",
            "is_peak_season",
            "is_low_season",
            "is_year_end",
            "is_spring_festival",
        ]
    )

    # --- Step 1: Load data ---
    update_progress(job_id, 5, "Loading data...")
    df = pd.read_excel(file_path)
    df = df.rename(columns={"Unnamed: 2": "YEAR"})
    update_progress(job_id, 10, f"Loaded {len(df):,} records")

    # Determine years and target items
    all_years = sorted(df["YEAR"].unique())
    max_year = max(all_years)

    items_prev_year = set(df[df["YEAR"] == max_year - 1]["ORDERED_ITEM"].unique())
    items_current_year = set(df[df["YEAR"] == max_year]["ORDERED_ITEM"].unique())
    target_items = items_prev_year & items_current_year
    update_progress(job_id, 15, f"Found {len(target_items)} target items")

    # Training data: all years except current year
    train_years = [y for y in all_years if y < max_year]
    df_train = df[
        (df["ORDERED_ITEM"].isin(target_items)) & (df["YEAR"].isin(train_years))
    ].copy()

    df_monthly = (
        df_train.groupby(["ORDERED_ITEM", "CUSTOMER", "YEAR", "MM"])["SHIPPED_QUANTITY"]
        .sum()
        .reset_index()
    )
    df_monthly.columns = ["item", "customer", "year", "month", "quantity"]
    update_progress(job_id, 20, f"Monthly aggregated: {len(df_monthly)} records")

    # Current year Q1 data for trend
    df_current_q1 = df[
        (df["ORDERED_ITEM"].isin(target_items))
        & (df["YEAR"] == max_year)
        & (df["MM"].isin([1, 2, 3]))
    ].copy()
    df_current_q1_monthly = (
        df_current_q1.groupby(["ORDERED_ITEM", "CUSTOMER", "YEAR", "MM"])[
            "SHIPPED_QUANTITY"
        ]
        .sum()
        .reset_index()
    )
    df_current_q1_monthly.columns = ["item", "customer", "year", "month", "quantity"]

    # Classify combos
    combo_months = (
        df_monthly.groupby(["item", "customer"]).size().reset_index(name="month_count")
    )
    sufficient_combos = combo_months[combo_months["month_count"] >= MIN_TRAINING_MONTHS]
    insufficient_combos = combo_months[
        combo_months["month_count"] < MIN_TRAINING_MONTHS
    ]

    # --- Step 2: Trend factors ---
    update_progress(job_id, 25, "Calculating trend factors...")
    if USE_RECENT_TREND:
        trend_factors = calculate_trend_factor(df_monthly, df_current_q1_monthly)
    else:
        trend_factors = {}

    # --- Step 3: Features ---
    update_progress(job_id, 30, "Engineering time features...")
    df_monthly = add_time_features(df_monthly)

    # --- Step 4: Prepare training data ---
    update_progress(job_id, 35, "Preparing training sequences...")
    X_qty, X_feat, y, _, weights = prepare_sequences(
        df_monthly, sufficient_combos, SEQ_LEN, feature_cols
    )

    if len(X_qty) == 0:
        raise ValueError(
            "No valid training sequences found. Need at least "
            f"{MIN_TRAINING_MONTHS} months of historical data per item+customer."
        )

    qty_scaler = StandardScaler()
    X_qty_scaled = qty_scaler.fit_transform(X_qty.reshape(-1, 1)).reshape(X_qty.shape)
    y_scaled = qty_scaler.transform(y.reshape(-1, 1)).flatten()

    feat_scaler = MinMaxScaler()
    X_feat_scaled = feat_scaler.fit_transform(
        X_feat.reshape(-1, len(feature_cols))
    ).reshape(X_feat.shape)

    dataset = TimeSeriesDataset(
        torch.FloatTensor(X_qty_scaled).unsqueeze(-1),
        torch.FloatTensor(X_feat_scaled),
        torch.FloatTensor(y_scaled),
        torch.FloatTensor(weights),
    )
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    update_progress(job_id, 40, f"Training sequences: {len(X_qty)}")

    # --- Step 5: Train model ---
    model = EnhancedTFT(
        input_size=1,
        feature_size=len(feature_cols),
        hidden_size=HIDDEN_SIZE,
        num_heads=NUM_HEADS,
        dropout=DROPOUT,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    model.train()
    total_epochs = NUM_EPOCHS
    for epoch in range(total_epochs):
        total_loss = 0
        for batch_qty, batch_feat, batch_y, batch_weight in train_loader:
            batch_qty = batch_qty.to(device)
            batch_feat = batch_feat.to(device)
            batch_y = batch_y.to(device)
            batch_weight = batch_weight.to(device)
            optimizer.zero_grad()
            outputs = model(batch_qty, batch_feat)
            # Weighted MSE loss
            loss = (batch_weight * (outputs - batch_y) ** 2).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Progress: 40 -> 70
        progress_pct = int(40 + (epoch + 1) / total_epochs * 30)
        if (epoch + 1) % 5 == 0 or epoch == total_epochs - 1:
            update_progress(
                job_id,
                progress_pct,
                f"Training epoch [{epoch + 1}/{total_epochs}] Loss: {total_loss / len(train_loader):.4f}",
            )

    update_progress(job_id, 70, "Model training complete.")

    # Determine prediction period based on actual data
    last_year = max_year
    last_month = int(df_monthly[df_monthly["year"] == last_year]["month"].max())
    pred_start = last_month + 1
    pred_year = last_year
    if pred_start > 12:
        pred_start = 1
        pred_year = last_year + 1

    # --- Step 6: Predict ---
    model.eval()
    predictions = []
    total_combos = len(sufficient_combos) + len(insufficient_combos)
    combo_idx = 0

    update_progress(
        job_id,
        72,
        f"Last historical: {last_year}-{last_month:02d}, predicting {predict_months} months...",
    )

    with torch.no_grad():
        for _, row in sufficient_combos.iterrows():
            combo_idx += 1
            item, customer = row["item"], row["customer"]
            combo_data = df_monthly[
                (df_monthly["item"] == item) & (df_monthly["customer"] == customer)
            ].sort_values(["year", "month"])
            quantities = combo_data["quantity"].values
            feat_matrix = combo_data[feature_cols].values

            current_qty = quantities[-SEQ_LEN:].copy()
            current_feat = feat_matrix[-SEQ_LEN:].copy()
            trend_factor = trend_factors.get((item, customer), 1.0)

            for pred_idx in range(predict_months):
                month = pred_start + pred_idx
                year = pred_year
                if month > 12:
                    month = month - 12
                    year = pred_year + 1

                month_features = {
                    "month": month,
                    "quarter": (month - 1) // 3 + 1,
                    "is_peak_season": 1 if month in [9, 10, 11, 12] else 0,
                    "is_low_season": 1 if month in [1, 2, 3] else 0,
                    "is_year_end": 1 if month in [11, 12] else 0,
                    "is_spring_festival": 1 if month in [2, 3] else 0,
                    "yoy_growth_rate": 0.0,  # Default for prediction months
                }
                next_feat = np.array([[month_features[col] for col in feature_cols]])

                qty_scaled = qty_scaler.transform(
                    current_qty[-SEQ_LEN:].reshape(-1, 1)
                ).flatten()
                feat_scaled = feat_scaler.transform(
                    np.vstack([current_feat, next_feat])[-SEQ_LEN:]
                )

                qty_tensor = (
                    torch.FloatTensor(qty_scaled).unsqueeze(0).unsqueeze(-1).to(device)
                )
                feat_tensor = torch.FloatTensor(feat_scaled).unsqueeze(0).to(device)

                pred_scaled = model(qty_tensor, feat_tensor).cpu().numpy()
                pred = qty_scaler.inverse_transform(pred_scaled.reshape(-1, 1))[0, 0]
                pred = max(0, pred)

                if USE_RECENT_TREND and (item, customer) in trend_factors:
                    pred_adjusted = (
                        pred * (1 - TREND_SMOOTHING_FACTOR)
                        + pred * trend_factor * TREND_SMOOTHING_FACTOR
                    )
                    pred = pred_adjusted

                predictions.append(
                    {
                        "item": item,
                        "customer": customer,
                        "year": year,
                        "month": month,
                        "quantity": round(pred, 2),
                        "method": "TFT_with_trend",
                        "trend_factor": round(trend_factor, 4),
                    }
                )
                current_qty = np.append(current_qty[1:], pred)
                current_feat = np.vstack([current_feat[1:], next_feat])

            # Progress update during prediction
            pct = int(72 + combo_idx / total_combos * 18)
            update_progress(job_id, pct, f"Predicting... ({combo_idx}/{total_combos})")

    # Historical match for insufficient combos
    for _, row in insufficient_combos.iterrows():
        combo_idx += 1
        item, customer = row["item"], row["customer"]
        combo_last = df_monthly[
            (df_monthly["item"] == item)
            & (df_monthly["customer"] == customer)
            & (df_monthly["year"] == train_years[-1])
        ]
        trend_factor = trend_factors.get((item, customer), 1.0)

        for pred_idx in range(predict_months):
            month = pred_start + pred_idx
            year = pred_year
            if month > 12:
                month = month - 12
                year = pred_year + 1

            hist_data = combo_last[combo_last["month"] == month]
            if len(hist_data) > 0:
                pred = float(hist_data["quantity"].values[0])
                if USE_RECENT_TREND and (item, customer) in trend_factors:
                    pred = pred * trend_factor
            else:
                pred = 0

            predictions.append(
                {
                    "item": item,
                    "customer": customer,
                    "year": year,
                    "month": month,
                    "quantity": round(pred, 2),
                    "method": "Historical_with_trend",
                    "trend_factor": round(trend_factor, 4),
                }
            )

        pct = int(72 + combo_idx / total_combos * 18)
        update_progress(job_id, pct, f"Predicting... ({combo_idx}/{total_combos})")

    # --- Step 7: Save results ---
    update_progress(job_id, 92, "Generating reports...")

    os.makedirs(output_dir, exist_ok=True)

    df_predictions = pd.DataFrame(predictions)

    # Generate month columns for wide format with year transition support
    df_predictions["ym"] = (
        df_predictions["year"].astype(str)
        + "-"
        + df_predictions["month"].astype(str).str.zfill(2)
    )
    df_wide = df_predictions.pivot_table(
        index=["item", "customer"], columns="ym", values="quantity", aggfunc="sum"
    ).reset_index()
    df_wide.columns = ["item", "customer"] + list(df_wide.columns[2:])

    csv_path = os.path.join(output_dir, "forecast.csv")
    df_predictions.to_csv(csv_path, index=False, encoding="utf-8-sig")

    wide_csv_path = os.path.join(output_dir, "forecast_wide.csv")
    df_wide.to_csv(wide_csv_path, index=False, encoding="utf-8-sig")

    # Build monthly totals with year-month keys
    monthly_totals = {}
    for _, row in df_predictions.iterrows():
        key = f"{row['year']}-{int(row['month']):02d}"
        monthly_totals[key] = monthly_totals.get(key, 0) + row["quantity"]

    # Build predict_months list with year-month keys
    predict_months_list = []
    for i in range(predict_months):
        m = pred_start + i
        y = pred_year
        if m > 12:
            m = m - 12
            y = pred_year + 1
        predict_months_list.append(f"{y}-{m:02d}")

    summary = {
        "total_records": len(df_predictions),
        "total_combos": len(df_predictions.groupby(["item", "customer"])),
        "tft_records": len(
            df_predictions[df_predictions["method"] == "TFT_with_trend"]
        ),
        "historical_records": len(
            df_predictions[df_predictions["method"] == "Historical_with_trend"]
        ),
        "monthly_totals": monthly_totals,
        "predict_year": pred_year,
        "avg_trend_factor": float(np.mean(list(trend_factors.values())))
        if trend_factors
        else None,
        "predict_months": predict_months_list,
    }

    update_progress(job_id, 100, "Forecast complete!")

    return csv_path, wide_csv_path, summary
