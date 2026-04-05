"""
Baseline-Aware Prediction Entry Point
"""

import logging
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler, MinMaxScaler

logger = logging.getLogger(__name__)

from forecast.services.data_loader import (
    ActualSalesLoader,
    BaselineLoader,
    DataMerger,
    CUSTOMER_NUMBER_CORRECTIONS,
)
from forecast.services.predictor import (
    EnhancedTFT,
    TimeSeriesDataset,
    add_time_features,
    prepare_sequences,
    update_progress,
    TRAIN_FEATURE_COLS,
    MIN_TRAINING_MONTHS,
    SEQ_LEN,
    NUM_EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    HIDDEN_SIZE,
    NUM_HEADS,
    DROPOUT,
    SPARSE_WEIGHT_MULTIPLIER,
)


def _calculate_smart_blend_weight(
    hist_mean: float,
    hist_std: float,
    nonzero_ratio: float,
    base_baseline_weight: float,
) -> float:
    """
    Calculate smart blend weight based on data quality.
    
    Strategy:
    - Stable sequences (low volatility, high density): TFT weight higher
    - Sparse sequences (many zeros): baseline weight higher
    - High volatility sequences: moderate blend
    
    Args:
        hist_mean: Historical mean quantity
        hist_std: Historical standard deviation
        nonzero_ratio: Ratio of non-zero months
        base_baseline_weight: User-specified base baseline weight
        
    Returns:
        Adjusted baseline weight for blending
    """
    # Coefficient of variation (volatility measure)
    cv = hist_std / max(hist_mean, 1) if hist_mean > 0 else 0
    
    # Stability score: lower CV and higher density = more stable
    stability_score = (1 - min(cv, 2) / 2) * nonzero_ratio
    
    # Adjust baseline weight based on stability
    # - High stability (score > 0.7): reduce baseline weight (TFT learned well)
    # - Low stability (score < 0.3): increase baseline weight (trust human more)
    # - Moderate: use base weight
    
    if stability_score > 0.7:
        # Stable sequence: TFT learned patterns well, reduce baseline reliance
        adjustment = -0.15
    elif stability_score < 0.3:
        # Unstable/sparse sequence: TFT struggles, trust baseline more
        adjustment = +0.15
    else:
        # Moderate: slight adjustment
        adjustment = (0.5 - stability_score) * 0.2
    
    # Apply adjustment, clamped to [0.2, 0.8]
    adjusted_weight = max(0.2, min(0.8, base_baseline_weight + adjustment))
    
    return adjusted_weight


def run_baseline_prediction(
    job_id,
    actual_file_path,
    baseline_file_path,
    predict_months,
    output_dir,
    baseline_weight=0.7,
):
    """
    Main prediction entry point with baseline support.

    Args:
        job_id: Unique job identifier
        actual_file_path: Path to actual sales Excel file
        baseline_file_path: Path to baseline forecast Excel file
        predict_months: Number of months to predict (4-12, max 9)
        output_dir: Directory to save results
        baseline_weight: Base weight for baseline in blend (0-1), default 0.7
                        Actual weight is adjusted dynamically based on data quality.

    Returns:
        tuple: (csv_path, wide_csv_path, summary_dict)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Use TRAIN_FEATURE_COLS (without baseline) for training
    # This ensures TFT learns real sales patterns, not artificial baseline patterns
    feature_cols = TRAIN_FEATURE_COLS

    # --- Step 1: Load and prepare data ---
    update_progress(job_id, 5, "Loading actual sales data...")
    actual_loader = ActualSalesLoader(CUSTOMER_NUMBER_CORRECTIONS)
    baseline_loader = BaselineLoader()
    merger = DataMerger(actual_loader, baseline_loader)

    actual_df = actual_loader.load(actual_file_path)
    baseline_df = baseline_loader.load(baseline_file_path)

    # Determine prediction period based on actual data
    last_year = int(actual_df["year"].max())
    last_month = int(actual_df[actual_df["year"] == last_year]["month"].max())
    pred_start = last_month + 1
    pred_year = last_year
    if pred_start > 12:
        pred_start = 1
        pred_year = last_year + 1
    pred_end = pred_start + predict_months - 1
    if pred_end > 12:
        pred_end = 12

    data = merger.prepare_training_data(actual_df, baseline_df)
    train_df = data["train_df"]
    predict_df = data["predict_df"]
    combos_with_history = data["combos_with_history"]
    combos_baseline_only = data["combos_baseline_only"]

    update_progress(
        job_id,
        10,
        f"Loaded {len(actual_df):,} actual records, {len(baseline_df):,} baseline records",
    )
    update_progress(
        job_id,
        12,
        f"Last historical: {last_year}-{last_month:02d}, predicting {predict_months} months",
    )
    update_progress(
        job_id,
        12,
        f"Combos with history: {len(combos_with_history)}, baseline-only: {len(combos_baseline_only)}",
    )

    # --- Step 2: Prepare training data ---
    update_progress(job_id, 20, "Preparing training data...")
    train_df = add_time_features(train_df)

    combo_months = (
        train_df.groupby(["item", "customer"]).size().reset_index(name="month_count")
    )

    # Log combos with insufficient months
    insufficient_combos = combo_months[combo_months["month_count"] < MIN_TRAINING_MONTHS]
    if len(insufficient_combos) > 0:
        logger.info(f"Combos with < {MIN_TRAINING_MONTHS} months: {len(insufficient_combos)}")
        for _, r in insufficient_combos.head(10).iterrows():
            logger.info(f"  {r['item']} + {r['customer']}: {r['month_count']} months")

    # Log combos in combos_with_history but with insufficient months
    combos_in_history_but_insufficient = [
        (item, customer) for item, customer in combos_with_history
        if (item, customer) not in set(zip(combo_months["item"], combo_months["customer"]))
        or combo_months[(combo_months["item"] == item) & (combo_months["customer"] == customer)]["month_count"].values[0] < MIN_TRAINING_MONTHS
    ]
    if combos_in_history_but_insufficient:
        logger.info(f"Combos in history but < {MIN_TRAINING_MONTHS} months: {len(combos_in_history_but_insufficient)}")
        for item, customer in combos_in_history_but_insufficient[:10]:
            month_count = 0
            match = combo_months[(combo_months["item"] == item) & (combo_months["customer"] == customer)]
            if len(match) > 0:
                month_count = match["month_count"].values[0]
            logger.info(f"  {item} + {customer}: {month_count} months")

    sufficient_combos = combo_months[combo_months["month_count"] >= MIN_TRAINING_MONTHS]
    sufficient_combos = sufficient_combos[
        sufficient_combos.apply(
            lambda r: (r["item"], r["customer"]) in combos_with_history, axis=1
        )
    ]

    # === Training Data Statistics ===
    logger.info(f"Total combos with history: {len(combos_with_history)}")
    logger.info(
        f"Combos with >= {MIN_TRAINING_MONTHS} months: {len(sufficient_combos)}"
    )

    month_dist = combo_months["month_count"].value_counts().sort_index()
    logger.info(f"Month count distribution: {month_dist.to_dict()}")

    train_qty = train_df["quantity"].values
    zero_ratio = (train_qty == 0).sum() / len(train_qty) * 100
    logger.info(f"Training data: {len(train_qty)} records, {zero_ratio:.1f}% zeros")
    logger.info(
        f"Quantity stats: min={train_qty.min():.1f}, max={train_qty.max():.1f}, mean={train_qty.mean():.1f}"
    )

    X_qty, X_feat, y, _, weights = prepare_sequences(
        train_df, sufficient_combos, SEQ_LEN, feature_cols
    )

    if len(X_qty) == 0:
        raise ValueError("No valid training sequences found.")

    # Scalers
    qty_scaler = StandardScaler()
    X_qty_scaled = qty_scaler.fit_transform(X_qty.reshape(-1, 1)).reshape(X_qty.shape)
    y_scaled = qty_scaler.transform(y.reshape(-1, 1)).flatten()

    feat_scaler = MinMaxScaler()
    X_feat_scaled = feat_scaler.fit_transform(
        X_feat.reshape(-1, len(feature_cols))
    ).reshape(X_feat.shape)

    # DataLoader
    dataset = TimeSeriesDataset(
        torch.FloatTensor(X_qty_scaled).unsqueeze(-1),
        torch.FloatTensor(X_feat_scaled),
        torch.FloatTensor(y_scaled),
        torch.FloatTensor(weights),
    )
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    update_progress(job_id, 30, f"Training sequences: {len(X_qty)}")

    # --- Step 3: Train model ---
    update_progress(job_id, 35, "Training model...")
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
    epoch_losses = []

    for epoch in range(total_epochs):
        total_loss = 0
        for batch_qty, batch_feat, batch_y, batch_weight in train_loader:
            batch_qty = batch_qty.to(device)
            batch_feat = batch_feat.to(device)
            batch_y = batch_y.to(device)
            batch_weight = batch_weight.to(device)
            optimizer.zero_grad()
            outputs = model(batch_qty, batch_feat)
            # Weighted MSE loss for sparse sequence emphasis
            loss = (batch_weight * (outputs - batch_y) ** 2).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        epoch_losses.append(avg_loss)

        progress_pct = int(35 + (epoch + 1) / total_epochs * 25)
        if (epoch + 1) % 10 == 0 or epoch == total_epochs - 1:
            logger.info(f"Epoch {epoch + 1}/{total_epochs}: Loss={avg_loss:.4f}")
            update_progress(
                job_id,
                progress_pct,
                f"Epoch [{epoch + 1}/{total_epochs}] Loss: {avg_loss:.4f}",
            )

    logger.info(f"=== Training Summary ===")
    logger.info(f"Initial loss: {epoch_losses[0]:.4f}")
    logger.info(f"Final loss: {epoch_losses[-1]:.4f}")
    logger.info(
        f"Loss reduction: {(epoch_losses[0] - epoch_losses[-1]) / epoch_losses[0] * 100:.1f}%"
    )
    logger.info(f"Training samples: {len(X_qty)}")

    update_progress(job_id, 60, "Training complete.")

    # --- Step 4: Two-tier prediction ---
    model.eval()
    predictions = []

    # Build baseline lookup
    baseline_lookup = {}
    for _, row in baseline_df.iterrows():
        key = (row["item"], row["customer"], row["month"])
        baseline_lookup[key] = row["baseline_qty"]

    # Pre-compute historical statistics for each combo (for smart blending)
    combo_history_stats = {}
    for _, row in sufficient_combos.iterrows():
        item, customer = row["item"], row["customer"]
        combo_data = train_df[
            (train_df["item"] == item) & (train_df["customer"] == customer)
        ]
        qty_vals = combo_data["quantity"].values
        hist_mean = np.mean(qty_vals)
        hist_std = np.std(qty_vals)
        nonzero_ratio = np.sum(qty_vals > 0) / len(qty_vals)
        combo_history_stats[(item, customer)] = {
            "mean": hist_mean,
            "std": hist_std,
            "nonzero_ratio": nonzero_ratio,
            "sparse_item": 1 if nonzero_ratio < 0.5 else 0,
        }

    total_combos = len(combos_with_history) + len(combos_baseline_only)
    combo_idx = 0

    update_progress(job_id, 65, "Predicting with TFT + baseline...")

    # Tier 1: TFT predictions for combos with history
    with torch.no_grad():
        for _, row in sufficient_combos.iterrows():
            combo_idx += 1
            item, customer = row["item"], row["customer"]

            combo_data = train_df[
                (train_df["item"] == item) & (train_df["customer"] == customer)
            ].sort_values(["year", "month"])

            quantities = combo_data["quantity"].values
            feat_matrix = combo_data[feature_cols].values
            baseline_vals = combo_data["baseline_qty"].values

            current_qty = quantities[-SEQ_LEN:].copy()
            current_feat = feat_matrix[-SEQ_LEN:].copy()
            current_baseline = baseline_vals[-SEQ_LEN:].copy()

            # Get pre-computed stats for this combo
            stats = combo_history_stats.get(
                (item, customer), 
                {"mean": 0, "std": 0, "nonzero_ratio": 0, "sparse_item": 0}
            )
            hist_mean = stats["mean"]
            hist_std = stats["std"]
            nonzero_ratio = stats["nonzero_ratio"]
            sparse_item = stats["sparse_item"]

            for pred_idx in range(predict_months):
                month = pred_start + pred_idx
                year = pred_year
                if month > 12:
                    month = month - 12
                    year = pred_year + 1

                baseline = baseline_lookup.get((item, customer, month), 0)

                # Prediction features use TRAIN_FEATURE_COLS (no baseline dependency)
                month_features = {
                    "month": month,
                    "quarter": (month - 1) // 3 + 1,
                    "is_peak_season": 1 if month in [9, 10, 11, 12] else 0,
                    "is_low_season": 1 if month in [1, 2, 3] else 0,
                    "is_year_end": 1 if month in [11, 12] else 0,
                    "is_spring_festival": 1 if month in [2, 3] else 0,
                    "sparse_item": sparse_item,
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

                tft_pred_raw = model(qty_tensor, feat_tensor).cpu().numpy()
                tft_pred = qty_scaler.inverse_transform(tft_pred_raw.reshape(-1, 1))[0, 0]
                tft_pred_original = tft_pred

                # Post-processing: use historical mean when tft_pred < 0
                if tft_pred_original < 0:
                    # Use historical mean as fallback (capped at reasonable range)
                    fallback_value = max(0, hist_mean) if hist_mean > 0 else baseline
                    logger.warning(
                        f"tft_pred negative: {item}+{customer} month={month} "
                        f"raw={tft_pred_raw[0]:.4f} original={tft_pred_original:.2f} "
                        f"-> fallback={fallback_value:.2f} (hist_mean={hist_mean:.1f})"
                    )
                    tft_pred = fallback_value
                else:
                    tft_pred = max(0, tft_pred)

                # Smart blending: adjust weight based on data quality
                smart_baseline_weight = _calculate_smart_blend_weight(
                    hist_mean=hist_mean,
                    hist_std=hist_std,
                    nonzero_ratio=nonzero_ratio,
                    base_baseline_weight=baseline_weight,
                )
                final_pred = (
                    smart_baseline_weight * tft_pred + (1 - smart_baseline_weight) * baseline
                )

                predictions.append(
                    {
                        "item": item,
                        "customer": customer,
                        "year": year,
                        "month": month,
                        "quantity": round(final_pred, 2),
                        "method": "TFT_with_baseline",
                        "baseline_qty": baseline,
                        "tft_pred": round(tft_pred, 2),
                        "blend_weight": round(smart_baseline_weight, 2),
                        "nonzero_ratio": round(nonzero_ratio, 2),
                    }
                )

                current_qty = np.append(current_qty[1:], final_pred)
                current_feat = np.vstack([current_feat[1:], next_feat])

            pct = int(65 + combo_idx / total_combos * 25)
            update_progress(job_id, pct, f"Predicting... ({combo_idx}/{total_combos})")

    # Tier 2: Baseline-only for combos without history
    update_progress(job_id, 85, "Adding baseline-only predictions...")
    baseline_only_combos = predict_df[
        predict_df.apply(
            lambda r: (r["item"], r["customer"]) in combos_baseline_only, axis=1
        )
    ]

    for _, row in baseline_only_combos.iterrows():
        item = row["item"]
        customer = row["customer"]
        month = row["month"]
        baseline = row["baseline_qty"]

        year = pred_year
        if month < pred_start:
            year = pred_year + 1

        predictions.append(
            {
                "item": item,
                "customer": customer,
                "year": year,
                "month": month,
                "quantity": round(baseline, 2),
                "method": "baseline_only",
                "baseline_qty": baseline,
                "tft_pred": None,
                "blend_weight": 0.0,  # 100% baseline
                "nonzero_ratio": None,
            }
        )

    # --- Step 5: Save results ---
    update_progress(job_id, 95, "Generating reports...")

    import os

    os.makedirs(output_dir, exist_ok=True)

    df_predictions = pd.DataFrame(predictions)

    # Save main forecast CSV
    csv_path = os.path.join(output_dir, "forecast.csv")
    df_predictions.to_csv(csv_path, index=False, encoding="utf-8-sig")
    logger.info(f"Saved forecast to {csv_path}")

    # Wide format - create combined year-month key
    df_predictions["ym"] = (
        df_predictions["year"].astype(str)
        + "-"
        + df_predictions["month"].astype(str).str.zfill(2)
    )
    df_wide = df_predictions.pivot_table(
        index=["item", "customer"], columns="ym", values="quantity", aggfunc="sum"
    ).reset_index()
    df_wide.columns = ["item", "customer"] + list(df_wide.columns[2:])
    wide_csv_path = os.path.join(output_dir, "forecast_wide.csv")
    df_wide.to_csv(wide_csv_path, index=False, encoding="utf-8-sig")

    # Generate baseline comparison CSV
    baseline_compare = baseline_df.copy()
    baseline_compare = baseline_compare.sort_values(["item", "customer", "month"])

    predictions_df = pd.DataFrame(predictions)
    predictions_df = predictions_df.sort_values(["item", "customer", "month"])

    baseline_compare = baseline_compare.merge(
        predictions_df[
            [
                "item",
                "customer",
                "month",
                "quantity",
                "method",
                "baseline_qty",
                "tft_pred",
                "blend_weight",
                "nonzero_ratio",
            ]
        ],
        on=["item", "customer", "month"],
        how="left",
        suffixes=("_baseline", "_pred"),
    )

    baseline_compare = baseline_compare.rename(
        columns={
            "quantity": "predicted_qty",
            "baseline_qty_pred": "baseline_qty",
        }
    )

    baseline_compare["difference"] = (
        baseline_compare["predicted_qty"] - baseline_compare["baseline_qty"]
    )
    baseline_compare["diff_pct"] = baseline_compare.apply(
        lambda row: (row["difference"] / row["baseline_qty"] * 100)
        if row["baseline_qty"] != 0 and pd.notna(row["baseline_qty"])
        else 0,
        axis=1,
    ).round(1)
    baseline_compare["method"] = baseline_compare["method"].fillna("baseline_only")

    baseline_compare = baseline_compare.sort_values(["item", "customer", "month"])

    baseline_csv_path = os.path.join(output_dir, "forecast_vs_baseline.csv")
    baseline_compare.to_csv(baseline_csv_path, index=False, encoding="utf-8-sig")

    logger.info(f"=== Prediction Statistics ===")
    logger.info(f"Total predictions: {len(df_predictions)}")
    logger.info(
        f"TFT predictions > 0: {len(df_predictions[df_predictions['tft_pred'].notna() & (df_predictions['tft_pred'] > 0)])}"
    )
    logger.info(
        f"TFT predictions = 0: {len(df_predictions[df_predictions['tft_pred'].notna() & (df_predictions['tft_pred'] == 0)])}"
    )
    logger.info(
        f"Baseline-only: {len(df_predictions[df_predictions['method'] == 'baseline_only'])}"
    )
    logger.info(
        f"Final predictions > 0: {len(df_predictions[df_predictions['quantity'] > 0])}"
    )
    logger.info(
        f"Final predictions = 0: {len(df_predictions[df_predictions['quantity'] == 0])}"
    )

    baseline_totals = baseline_df.groupby("month")["baseline_qty"].sum().to_dict()
    baseline_totals = {str(k): float(v) for k, v in sorted(baseline_totals.items())}

    # Calculate diff stats
    diff_values = baseline_compare["difference"].dropna()
    valid_pct = baseline_compare["diff_pct"].dropna()
    valid_pct = valid_pct[~valid_pct.replace([float("inf"), float("-inf")], 0).isna()]

    if len(diff_values) > 0:
        diff_stats = {
            "avg_diff": float(diff_values.mean()),
            "max_diff": float(diff_values.max()),
            "min_diff": float(diff_values.min()),
            "avg_diff_pct": float(valid_pct.mean()) if len(valid_pct) > 0 else 0,
        }
    else:
        diff_stats = {}

    # Method stats
    method_counts = df_predictions["method"].value_counts().to_dict()
    method_stats = {k: int(v) for k, v in method_counts.items()}

    # Build monthly totals with year-month keys
    monthly_totals = {}
    for _, row in df_predictions.iterrows():
        key = f"{row['year']}-{int(row['month']):02d}"
        monthly_totals[key] = monthly_totals.get(key, 0) + row["quantity"]

    # Build baseline totals with year-month keys
    baseline_totals = {}
    for _, row in baseline_df.iterrows():
        key = f"2026-{int(row['month']):02d}"
        baseline_totals[key] = baseline_totals.get(key, 0) + row["baseline_qty"]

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
        "tft_with_baseline_records": len(
            df_predictions[df_predictions["method"] == "TFT_with_baseline"]
        ),
        "baseline_only_records": len(
            df_predictions[df_predictions["method"] == "baseline_only"]
        ),
        "tft_pred_nonzero": len(
            df_predictions[
                df_predictions["tft_pred"].notna() & (df_predictions["tft_pred"] > 0)
            ]
        ),
        "tft_pred_zero": len(
            df_predictions[
                df_predictions["tft_pred"].notna() & (df_predictions["tft_pred"] == 0)
            ]
        ),
        "final_pred_nonzero": len(df_predictions[df_predictions["quantity"] > 0]),
        "final_pred_zero": len(df_predictions[df_predictions["quantity"] == 0]),
        "monthly_totals": monthly_totals,
        "baseline_totals": baseline_totals,
        "predict_year": pred_year,
        "predict_months": predict_months_list,
        "baseline_weight": baseline_weight,
        "method_stats": method_stats,
        "diff_stats": diff_stats,
    }

    update_progress(job_id, 100, "Forecast complete!")

    return csv_path, wide_csv_path, baseline_csv_path, summary
