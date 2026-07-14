import logging
from typing import Any, Mapping, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


def temporal_split(
    df: pd.DataFrame,
    split_params: Optional[Mapping[str, Any]] = None,
    *,
    date_column: Optional[str] = None,
    train_ratio: Optional[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into temporal train/validation partitions by auction date.

    Dates are kept intact, ensuring rows sharing the same timestamp stay together.

    Args:
        df (pd.DataFrame): The input DataFrame to split.
        split_params (Mapping[str, Any], optional): Parameter dictionary from the Kedro catalog.
            Supported keys are ``date_column`` and ``train_ratio``.
        date_column (str, optional): Override for the column containing date information.
        train_ratio (float, optional): Override for the proportion of data to include in the training set (between 0 and 1).

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: A tuple containing the training and validation DataFrames.

    Raises:
        KeyError: If the specified date_column is not found in the DataFrame.
        ValueError: If the date_column does not contain any valid datetime values.
        ValueError: If train_ratio is not between 0 and 1.
    """
    split_params = split_params or {}
    date_column = date_column or split_params.get("date_column", "Auction Date")
    train_ratio = train_ratio or split_params.get("train_ratio", 0.8)

    if date_column not in df.columns:
        raise KeyError(f"Column '{date_column}' not found in DataFrame.")

    if not 0 < train_ratio < 1:
        raise ValueError(
            f"'train_ratio' must be within the open interval (0, 1). Received {train_ratio}."
        )

    data = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(data[date_column]):
        data[date_column] = pd.to_datetime(data[date_column], utc=True, errors="coerce")

    if data[date_column].isna().all():
        raise ValueError(
            f"Column '{date_column}' must contain at least one valid datetime value."
        )

    grouped = data.groupby(date_column, dropna=True).size().sort_index()
    if grouped.empty:
        logger.warning(
            "No rows available after grouping by '%s'; returning empty splits.",
            date_column,
        )
        return data.iloc[0:0], data.iloc[0:0]

    if len(grouped) == 1:
        logger.warning(
            "Only one distinct %s value present; validation split will be empty.",
            date_column,
        )
        train_df = data.sort_values(date_column).reset_index(drop=True)
        return train_df, data.iloc[0:0].copy()

    total_rows = len(data)
    threshold = total_rows * train_ratio
    cumulative = grouped.cumsum()

    boundary_position = None
    for idx, count in enumerate(cumulative):
        if count >= threshold:
            boundary_position = idx
            break
    if boundary_position is None:
        boundary_position = len(grouped) - 1

    if boundary_position == 0:
        candidate_dates = grouped.index[:1]
    else:
        include_current = cumulative.iloc[boundary_position]
        exclude_current = cumulative.iloc[boundary_position - 1]
        if abs(include_current - threshold) <= abs(threshold - exclude_current):
            candidate_dates = grouped.index[: boundary_position + 1]
        else:
            candidate_dates = grouped.index[:boundary_position]

    if len(candidate_dates) == 0:
        candidate_dates = grouped.index[:1]

    if len(candidate_dates) == len(grouped):
        candidate_dates = candidate_dates[:-1]

    train_dates = set(candidate_dates)
    train_df = (
        data[data[date_column].isin(train_dates)]
        .sort_values(date_column)
        .reset_index(drop=True)
    )
    validation_df = (
        data[~data[date_column].isin(train_dates)]
        .sort_values(date_column)
        .reset_index(drop=True)
    )

    logger.info(
        "Temporal split completed: %d train rows across %d dates, %d validation rows across %d dates.",
        len(train_df),
        train_df[date_column].nunique(),
        len(validation_df),
        validation_df[date_column].nunique(),
    )
    return train_df, validation_df
