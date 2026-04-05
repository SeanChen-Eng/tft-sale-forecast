"""
Data Loading Module for Baseline-Aware TFT Forecast

Handles loading and merging of actual sales data and baseline forecasts.
"""

import logging
import pandas as pd
import numpy as np
from typing import Tuple, Set

logger = logging.getLogger(__name__)


# ==================== Customer Corrections ====================
CUSTOMER_NUMBER_CORRECTIONS = {
    "HHK61284": "HGZD1015",
    "HHK61312": "HGZD1016",
    "HHK47662": "HGZD1020",
    "HHK62133": "HGZD1007",
}


class ActualSalesLoader:
    """Load and aggregate actual sales data."""

    def __init__(self, corrections: dict = None):
        self.corrections = corrections or CUSTOMER_NUMBER_CORRECTIONS

    def load(self, file_path: str) -> pd.DataFrame:
        """
        Load Excel and aggregate by item+customer+year+month.

        Returns DataFrame with columns:
        - item: item code
        - customer: customer code (corrected)
        - year: year
        - month: month
        - quantity: aggregated shipped quantity
        """
        df = pd.read_excel(file_path)

        # Apply customer corrections
        if "CUSTOMER_NUMBER" in df.columns:
            df["CUSTOMER_NUMBER"] = df["CUSTOMER_NUMBER"].apply(
                lambda x: self.corrections.get(x, x)
            )

        # Aggregate by item+customer+year+month
        df_agg = (
            df.groupby(["ORDERED_ITEM", "CUSTOMER_NUMBER", "YYYY", "MM"])[
                "SHIPPED_QUANTITY"
            ]
            .sum()
            .reset_index()
        )

        # Rename columns
        df_agg.columns = ["item", "customer", "year", "month", "quantity"]

        # Clean negative quantities
        df_agg["quantity"] = df_agg["quantity"].clip(lower=0)

        return df_agg

    def get_combos_with_history(self, df: pd.DataFrame) -> Set[Tuple[str, str]]:
        """Return unique (item, customer) combinations that have history."""
        return set(zip(df["item"], df["customer"]))


class BaselineLoader:
    """Load and transform baseline forecast data."""

    def load(self, file_path: str) -> pd.DataFrame:
        df = pd.read_excel(file_path)

        id_cols = ["Item code", "Customer code"]
        month_cols = [
            col for col in df.columns if col not in id_cols and col != "FCST TTL QTY"
        ]

        df = df.rename(columns={"Item code": "item", "Customer code": "customer"})

        df_long = df.melt(
            id_vars=["item", "customer"],
            value_vars=month_cols,
            var_name="month_str",
            value_name="baseline_qty",
        )

        def extract_month(col_name):
            if hasattr(col_name, "month"):
                return col_name.month
            try:
                parts = str(col_name).split("-")
                return int(parts[1])
            except:
                return None

        df_long["month"] = df_long["month_str"].apply(extract_month)
        df_long["year"] = 2026

        df_long = df_long.dropna(subset=["baseline_qty"])
        df_long = df_long[df_long["month"].notna()]
        df_long = df_long[["item", "customer", "year", "month", "baseline_qty"]]

        return df_long

    def get_all_combos(self, df: pd.DataFrame) -> Set[Tuple[str, str]]:
        """Return all (item, customer) combinations from baseline."""
        return set(zip(df["item"], df["customer"]))


class DataMerger:
    """Merge actual sales with baseline data."""

    def __init__(
        self, actual_loader: ActualSalesLoader, baseline_loader: BaselineLoader
    ):
        self.actual_loader = actual_loader
        self.baseline_loader = baseline_loader

    def merge(
        self, actual_df: pd.DataFrame, baseline_df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Set, Set]:
        """
        Merge actual sales with baseline data.

        Returns:
        - train_df: DataFrame for training (has history)
          Columns: item, customer, year, month, quantity, baseline_qty
        - predict_df: DataFrame for prediction (from baseline)
          Columns: item, customer, year, month, baseline_qty
        - combos_with_history: set of (item, customer) with training data
        - combos_baseline_only: set of (item, customer) without history
        """
        baseline_combos = self.baseline_loader.get_all_combos(baseline_df)
        actual_combos = self.actual_loader.get_combos_with_history(actual_df)

        # Classify combinations
        combos_with_history = baseline_combos & actual_combos
        combos_baseline_only = baseline_combos - actual_combos

        # Create prediction dataframe (all baseline combos)
        predict_df = baseline_df.copy()

        # Create training dataframe
        # Merge baseline to actual for combos with history
        # For training: baseline_qty is only relevant for 2026 Q2-Q4
        train_df = actual_df.copy()

        # Add baseline_qty column (0 for historical, will be filled for 2026 Q2-Q4)
        train_df["baseline_qty"] = 0.0

        # For 2026 predictions that have baseline:
        # We need to create a combined dataset for model training
        # where baseline_qty is provided as a known covariate

        # Get 2026 Q2-Q4 baseline data for combos with history
        baseline_q2q4 = baseline_df[
            baseline_df["month"].isin([4, 5, 6, 7, 8, 9, 10, 11, 12])
        ]
        baseline_q2q4 = baseline_q2q4[
            baseline_q2q4.apply(
                lambda row: (row["item"], row["customer"]) in combos_with_history,
                axis=1,
            )
        ]

        # Add year and month columns properly for baseline_q2q4
        if len(baseline_q2q4) > 0:
            # Merge actual 2026 Q1 data with baseline Q2-Q4
            actual_2026_q1 = actual_df[
                (actual_df["year"] == 2026) & (actual_df["month"].isin([1, 2, 3]))
            ]

            # Create combined training data
            # For each combo with history, create sequences
            train_df = actual_df.copy()
            train_df["baseline_qty"] = 0.0

            # Add baseline data for 2026 Q2-Q4
            train_df = pd.concat([train_df, baseline_q2q4], ignore_index=True)

        return train_df, predict_df, combos_with_history, combos_baseline_only

    def prepare_training_data(
        self, actual_df: pd.DataFrame, baseline_df: pd.DataFrame
    ) -> dict:
        """
        Prepare all data needed for training and prediction.

        Returns dict with:
        - train_df: training data with baseline feature
        - predict_df: baseline data for prediction
        - combos_with_history: combos for TFT prediction
        - combos_baseline_only: combos for baseline-only prediction
        - baseline_df: original baseline data
        """
        baseline_combos = self.baseline_loader.get_all_combos(baseline_df)
        actual_combos = self.actual_loader.get_combos_with_history(actual_df)

        combos_with_history = baseline_combos & actual_combos
        combos_baseline_only = baseline_combos - actual_combos

        # Log combo statistics
        logger.info(f"=== Combo Statistics ===")
        logger.info(f"Baseline combos: {len(baseline_combos)}")
        logger.info(f"Actual combos (with history): {len(actual_combos)}")
        logger.info(f"Combos with history (intersection): {len(combos_with_history)}")
        logger.info(f"Combos baseline-only (no actual): {len(combos_baseline_only)}")

        # Log combos in actual but not in baseline
        actual_not_in_baseline = actual_combos - baseline_combos
        if actual_not_in_baseline:
            logger.info(f"Combos in actual but NOT in baseline: {len(actual_not_in_baseline)}")
            for item, customer in list(actual_not_in_baseline)[:10]:
                logger.info(f"  {item} + {customer}")

        predict_df = baseline_df.copy()

        # Training data: actual historical data (2024-2025 + 2026 Q1)
        train_df = actual_df.copy()
        train_df["baseline_qty"] = 0.0

        # Add baseline data for combos with history (2026 Q2-Q4)
        # This allows model to learn baseline → actual relationship
        baseline_with_history = baseline_df[
            baseline_df.apply(
                lambda row: (row["item"], row["customer"]) in combos_with_history,
                axis=1,
            )
        ]

        if len(baseline_with_history) > 0:
            baseline_with_history = baseline_with_history.copy()
            baseline_with_history["year"] = 2026
            baseline_with_history["quantity"] = 0.0
            train_df = pd.concat([train_df, baseline_with_history], ignore_index=True)

        return {
            "train_df": train_df,
            "predict_df": predict_df,
            "combos_with_history": combos_with_history,
            "combos_baseline_only": combos_baseline_only,
            "baseline_df": baseline_df,
        }


def load_and_prepare_data(actual_file: str, baseline_file: str) -> dict:
    """
    Convenience function to load and prepare all data.

    Returns dict with training and prediction data.
    """
    actual_loader = ActualSalesLoader()
    baseline_loader = BaselineLoader()
    merger = DataMerger(actual_loader, baseline_loader)

    # Load data
    actual_df = actual_loader.load(actual_file)
    baseline_df = baseline_loader.load(baseline_file)

    # Prepare data
    return merger.prepare_training_data(actual_df, baseline_df)
