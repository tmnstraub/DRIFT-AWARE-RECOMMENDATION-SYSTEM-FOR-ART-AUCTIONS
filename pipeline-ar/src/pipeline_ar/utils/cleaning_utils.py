import logging
from copy import deepcopy
from typing import Any, Dict, Mapping, Optional

import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_CLEANING_CONFIG: Dict[str, Any] = {
    "drop_duplicates": True,
    "removal": {
        "remove_test_auctions": True,
        "test_auction_types": ["Test", "Testauktion"],
        "remove_zero_sold_auctions": True,
        "omitted_lot_pattern": "ENTFÄLLT",
        "omitted_lot_regex": True,
        "remove_inhouse_interactions": True,
        "require_city_for_interaction": True,
        "remove_rows_without_customer": True,
    },
    "estimates": {
        "drop_nan_lower": True,
        "upper_from_lower_factor": 1.1,
        "zero_lower_replacement": 20,
    },
    "datetime": {
        "convert": True,
        "column": "Auction Date",
    },
    "fill_values": {
        "ozl": "Unknown",
        "dimensions": "Unknown",
        "short_description_default": "Unknown",
        "portal_for_interaction": "None",
    },
    "type_conversion": {
        "customer_id": "Int64",
        "number_of_bids": "Int64",
        "number_of_winning_bids": "Int64",
    },
}


def _merge_config(defaults: Mapping[str, Any], overrides: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    merged = deepcopy(defaults)
    if not overrides:
        return merged
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


class CleaningService:
    """Orchestrates the cleaning steps using parameterised settings."""

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        self.config = _merge_config(DEFAULT_CLEANING_CONFIG, config)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Cleaning: creating interaction column.")
        cleaned_df = create_interaction_column(df)

        removal_cfg = self.config["removal"]
        logger.info("Cleaning: removing unfinished/test auctions.")
        cleaned_df = remove_unfinished_auctions(
            cleaned_df,
            remove_test_auctions=removal_cfg.get("remove_test_auctions", True),
            test_auction_types=removal_cfg.get("test_auction_types"),
            remove_zero_sold_auctions=removal_cfg.get("remove_zero_sold_auctions", True),
        )
        logger.info("Cleaning: removing omitted lots.")
        cleaned_df = remove_omitted_lots(
            cleaned_df,
            pattern=removal_cfg.get("omitted_lot_pattern"),
            regex=removal_cfg.get("omitted_lot_regex", True),
        )
        logger.info("Cleaning: removing in-house interactions.")
        cleaned_df = remove_inhouse_interactions(
            cleaned_df,
            enabled=removal_cfg.get("remove_inhouse_interactions", True),
            require_city_on_interaction=removal_cfg.get("require_city_for_interaction", True),
        )
        if removal_cfg.get("remove_rows_without_customer", True):
            logger.info("Cleaning: removing rows without customer.")
            cleaned_df = remove_rows_without_customer(cleaned_df)

        if self.config.get("drop_duplicates", True):
            before = len(cleaned_df)
            cleaned_df = cleaned_df.drop_duplicates()
            logger.info("Removed duplicate rows, remaining rows: %d", len(cleaned_df))
        else:
            logger.info("Skipping duplicate row removal per configuration.")

        estimates_cfg = self.config["estimates"]
        logger.info("Cleaning: normalizing estimate prices.")
        cleaned_df = clean_estimate_prices(
            cleaned_df,
            drop_nan_lower=estimates_cfg.get("drop_nan_lower", True),
            upper_from_lower_factor=estimates_cfg.get("upper_from_lower_factor", 1.1),
            zero_lower_replacement=estimates_cfg.get("zero_lower_replacement", 20),
        )

        datetime_cfg = self.config["datetime"]
        if datetime_cfg.get("convert", True):
            logger.info("Cleaning: converting auction date to datetime.")
            cleaned_df = datetime_conversion(cleaned_df, column=datetime_cfg.get("column", "Auction Date"))

        logger.info("Cleaning: fixing first interaction flag.")
        cleaned_df = clean_first_order(cleaned_df)

        fill_cfg = self.config["fill_values"]
        logger.info("Cleaning: filling OZL.")
        cleaned_df = replace_nan_ozl(cleaned_df, fill_value=fill_cfg.get("ozl", "Unknown"))
        logger.info("Cleaning: filling dimensions.")
        cleaned_df = replace_nan_dimensions(cleaned_df, fill_value=fill_cfg.get("dimensions", "Unknown"))
        logger.info("Cleaning: filling short descriptions.")
        cleaned_df = replace_nan_sdEN(
            cleaned_df,
            default_value=fill_cfg.get("short_description_default", "Unknown"),
        )
        logger.info("Cleaning: filling portal for interactions.")
        cleaned_df = replace_nan_portal(
            cleaned_df,
            fill_value=fill_cfg.get("portal_for_interaction", "None"),
        )

        type_cfg = self.config["type_conversion"]
        logger.info("Cleaning: applying type conversions.")
        cleaned_df["Customer ID"] = cleaned_df["Customer ID"].astype(type_cfg.get("customer_id", "Int64"))
        cleaned_df["Number of Bids"] = cleaned_df["Number of Bids"].astype(type_cfg.get("number_of_bids", "Int64"))
        cleaned_df["Number of Winning Bids"] = cleaned_df["Number of Winning Bids"].astype(
            type_cfg.get("number_of_winning_bids", "Int64")
        )
        logger.info("Number of Bids dtype: %s", cleaned_df["Number of Bids"].dtype)
        logger.info("Number of Winning Bids dtype: %s", cleaned_df["Number of Winning Bids"].dtype)

        return cleaned_df

#Feature Utilities
def create_interaction_column(df):
    #Create Interaction Column for simpler cleaning
    df['Interaction'] = df['Sold'] | df['Inquiry'] | df['PreBid']
    return df

#Conversion Utilities

def datetime_conversion(df, *, column: str = "Auction Date"):
    # Convert the Auction Date column to datetime and verify the result

    df[column] = pd.to_datetime(df[column], errors='coerce')

    datetime_dtypes = df.select_dtypes(include=['datetime64[ns]', 'datetimetz']).dtypes
    logger.info(f"Auction Date column dtype after conversion: {datetime_dtypes.get(column, 'Not Converted')}")

    return df

#REMOVAL UTILITIES

def remove_omitted_lots(df, *, pattern: Optional[str] = "ENTFÄLLT", regex: bool = True):
    #Remove lots that were removed from auction
    len_before = len(df)
    if pattern:
        df = df[~df['Short Description (DE)'].str.contains(pattern, na=False, regex=regex)]
        logger.info(f"Removed {len_before - len(df)} lots that were removed from auction")
    return df


def remove_unfinished_auctions(
    df,
    *,
    remove_test_auctions: bool = True,
    test_auction_types: Optional[list] = None,
    remove_zero_sold_auctions: bool = True,
):

    if test_auction_types is None:
        test_auction_types = ['Test', 'Testauktion']

    # Remove test auctions but keep auctions with 0% sold so inventory lots remain available for negatives
    len_before = len(df)
    if remove_test_auctions and test_auction_types:
        df = df[~df['Auction Type'].isin(test_auction_types)]
        logger.info(f"Removed {len_before - len(df)} test auctions")
        len_before = len(df)

    if remove_zero_sold_auctions:
        # Calculate the percentage of sold items per auction
        auction_sold_rate = df.groupby('Auction ID')['Sold'].mean()

        # Identify auctions where 0% of items were sold
        zero_sold_auctions = auction_sold_rate[auction_sold_rate == 0].index

        # Remove all entries from these auctions
        df = df[~df['Auction ID'].isin(zero_sold_auctions)]
        logger.info(f"Removed {len_before - len(df)} auctions with 0% sold items")

    return df

def remove_inhouse_interactions(
    df,
    *,
    enabled: bool = True,
    require_city_on_interaction: bool = True,
):

    #Showing of no Address means in-house interaction only 4 different inhouse customer IDs used
    if not enabled or not require_city_on_interaction:
        return df

    len_before = len(df)
    df = df[~((df["Interaction"] == True) & (df['City'].isna()))]
    logger.info(f"Removed {len_before - len(df)} in-house interactions")

    return df

def remove_rows_without_customer(df):
    # `cleaned_hist_data` is the customer-interaction log: one row per
    # (customer, lot, auction) interaction event. Rows without a Customer ID
    # are inventory-only artifacts and have no place here — the per-auction
    # lot universe lives separately in `cleaned_auction_lots.parquet`.
    #
    # Earlier behaviour kept NA-Customer rows when Interaction=False under
    # the rationale "for auction inventory coverage", but no downstream
    # consumer actually used them (feature_engineering filters them out at
    # `utils/feature_builders.py:_prepare_combined_frame` before any
    # modelling). The leak only contaminated `drift_profiling` and
    # `drift_detection` Phase-1 σ_PY readings. Filtering at source restores
    # the documented semantics.
    len_before = len(df)
    mask_drop = df["Customer ID"].isna()
    df = df[~mask_drop]
    logger.info(
        "Removed %d rows without Customer ID (interaction-log semantics).",
        len_before - len(df),
    )

    return df

def replace_nan_ozl(df, *, fill_value: str = "Unknown"):

    #Replace NaN in OZL with 'Unknown'
    nan_ozl_count = df['OZL'].isna().sum()
    df['OZL'] = df['OZL'].fillna(fill_value)
    logger.info(f"Replaced {nan_ozl_count} NaN values in OZL with '{fill_value}'")

    return df

def replace_nan_dimensions(df, *, fill_value: str = "Unknown"):
    
    #Replace NaN in Dimensions with 'Unknown'
    nan_dim_count = df['Dimensions'].isna().sum()
    df['Dimensions'] = df['Dimensions'].fillna(fill_value)
    logger.info(f"Replaced {nan_dim_count} NaN values in Dimensions with '{fill_value}'")

    return df

def replace_nan_sdEN(df, *, default_value: str = "Unknown"):

    #Replace NaN in Short Description (EN) with Short Description (DE) or 'Unknown' if both are NaN
    len_before = len(df)
    nan_sdEN_count = df['Short Description (EN)'].isna().sum()
    df['Short Description (EN)'] = df['Short Description (EN)'].fillna(df['Short Description (DE)'])
    df['Short Description (EN)'] = df['Short Description (EN)'].fillna(default_value)
    logger.info(f"Replaced {nan_sdEN_count} NaN values in Short Description (EN) with DE text")

    return df

def replace_nan_portal(df, *, fill_value: str = "None"):

    #Replace NaN in Portal with 'None' if Interaction is True
    nan_portal_count = df.loc[(df['Portal'].isna()) & (df['Interaction'] == True), 'Portal'].count()
    df.loc[(df['Portal'].isna()) & (df['Interaction'] == True), 'Portal'] = fill_value
    logger.info(f"Replaced {nan_portal_count} NaN values in Portal with '{fill_value}' for interactions")

    return df

#CLEANING UTILITIES

def clean_estimate_prices(
    df,
    *,
    drop_nan_lower: bool = True,
    upper_from_lower_factor: float = 1.1,
    zero_lower_replacement: float = 20,
):

    #Remove all rows where Lower Estimate Price is NaN because mainly returns or similar cases and also no upper price
    len_before = len(df)
    if drop_nan_lower:
        df = df[~df['Lower Estimate Price'].isna()]
        logger.info(f"Removed {len_before - len(df)} rows with NaN in Lower Estimate Price")
    else:
        logger.info("Skipping removal of rows with NaN Lower Estimate Price per configuration.")

    #Replace all NaNs in Upper Estimate Price with the value of Lower Estimate Price + 10%
    df.loc[df['Upper Estimate Price'].isna(), 'Upper Estimate Price'] = df['Lower Estimate Price'] * upper_from_lower_factor

    #Put for all columsn where Lower Estimate Price is 0 20 instead and for Upper Estimate Price = Lower Estimate Price + 10%
    df.loc[df['Lower Estimate Price'].eq(0), 'Lower Estimate Price'] = zero_lower_replacement
    df.loc[df['Upper Estimate Price'].eq(0), 'Upper Estimate Price'] = df['Lower Estimate Price'] * upper_from_lower_factor

    #Replace for rows where Lower > Upper the price of Upper Estimate Price equal to the value of Lower Estimate Price + 10%
    df.loc[df['Lower Estimate Price'] > df['Upper Estimate Price'], 'Upper Estimate Price'] = df['Lower Estimate Price'] * upper_from_lower_factor

    return df

def _first_interaction_offenders(df: pd.DataFrame) -> list:
    """Return Customer IDs whose First Interaction flag is set on a row that has earlier interactions."""
    flagged = df[
        (df['First Interaction'] == True)
        & df['Customer ID'].notna()
        & df['Auction Date'].notna()
    ]
    if flagged.empty:
        return []

    interactions = df[df['Interaction'] == True]
    earliest = interactions.groupby('Customer ID')['Auction Date'].min()

    flagged_min = flagged['Customer ID'].map(earliest)
    bad = flagged.loc[flagged['Auction Date'] > flagged_min, 'Customer ID']
    return bad.tolist()


def clean_first_order(df):
    # Ensure consistent naming and validate the First Interaction flag
    if 'First Interaction' not in df.columns:
        if 'First Order' in df.columns:
            df = df.rename(columns={'First Order': 'First Interaction'})
        else:
            df['First Interaction'] = False
    df['First Interaction'] = df['First Interaction'].fillna(False).astype(bool)

    first_interaction_issues = _first_interaction_offenders(df)
    logger.info(f"Total Customer IDs with First Interaction issues: {len(set(first_interaction_issues))}")

    # Fix only the customers that were identified with issues
    for customer_id in set(first_interaction_issues):
        customer_mask = df['Customer ID'] == customer_id
        interaction_mask = customer_mask & (df['Interaction'] == True) & df['Auction Date'].notna()
        if not interaction_mask.any():
            df.loc[customer_mask, 'First Interaction'] = False
            continue
        earliest_idx = df.loc[interaction_mask, 'Auction Date'].idxmin()
        df.loc[customer_mask, 'First Interaction'] = False
        df.loc[earliest_idx, 'First Interaction'] = True

    # Any rows without an interaction should not be flagged
    df.loc[df['Interaction'] != True, 'First Interaction'] = False

    post_issues = _first_interaction_offenders(df)
    logger.info(f"Remaining First Interaction issues after correction: {len(set(post_issues))}")
    if post_issues:
        logger.info("Sample problematic customers: %s", list(dict.fromkeys(post_issues))[:10])
    logger.info(f"Rows currently marked as First Interaction: {int(df['First Interaction'].sum())}")

    return df
