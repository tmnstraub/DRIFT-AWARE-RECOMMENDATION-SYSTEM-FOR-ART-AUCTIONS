"""
Shared utilities for running Great Expectations validations within the project.

These helpers keep all expectation-suite handling in a central place so that
pipelines and Streamlit pages can reuse the same logic without duplicating
code.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import pandas as pd
import yaml

# Human-readable descriptions for the expectation types used in the project.
EXPECTATION_DESCRIPTIONS: Dict[str, str] = {
    "expect_table_columns_to_match_ordered_list": "Column order",
    "expect_column_values_to_be_of_type": "Data type",
    "expect_column_values_to_not_be_null": "Non-null constraint",
    "expect_column_values_to_be_unique": "Uniqueness",
    "expect_column_values_to_be_in_set": "Value membership",
    "expect_column_values_to_be_between": "Value range",
}


@lru_cache(maxsize=1)
def _ge_imports() -> Optional[Dict[str, Any]]:
    """Lazily import Great Expectations to avoid importing when not installed."""
    try:
        import great_expectations as ge_module
        from great_expectations.core.batch import Batch
        from great_expectations.core.expectation_suite import ExpectationSuite
        from great_expectations.execution_engine import PandasExecutionEngine
        from great_expectations.expectations.expectation_configuration import (
            ExpectationConfiguration,
        )
        from great_expectations.validator.validator import Validator
    except ImportError:
        return None

    return {
        "ge": ge_module,
        "Batch": Batch,
        "ExpectationSuite": ExpectationSuite,
        "ExpectationConfiguration": ExpectationConfiguration,
        "PandasExecutionEngine": PandasExecutionEngine,
        "Validator": Validator,
    }


def _prepare_schema_definition(schema_definition: Any) -> Tuple[str, Dict[str, Any]]:
    """
    Normalise the schema configuration payload.

    The YAML files in ``conf/expectations`` are structured with a single root key.
    This helper makes it possible to pass either the raw YAML mapping (with the
    root key) or the already-extracted inner mapping. A filesystem path to the
    YAML file is also supported for convenience.
    """
    if isinstance(schema_definition, (str, Path)):
        schema_path = Path(schema_definition).expanduser().resolve()
        if not schema_path.exists():
            raise FileNotFoundError(
                f"Expectation schema file not found at: {schema_path}"
            )
        loaded = yaml.safe_load(schema_path.read_text())
        if not isinstance(loaded, Mapping):
            raise ValueError(
                f"Schema file {schema_path} must contain a mapping at the root."
            )
        return _prepare_schema_definition(loaded)

    if not isinstance(schema_definition, Mapping):
        raise TypeError(
            "Schema definition must be a mapping or path to a YAML file; "
            f"got {type(schema_definition)!r}."
        )

    if "columns" in schema_definition:
        expectation_suite_name = schema_definition.get(
            "expectation_suite_name", "default_suite"
        )
        return expectation_suite_name, dict(schema_definition)

    if len(schema_definition) != 1:
        raise ValueError(
            "Schema definition should contain exactly one root key when passing the "
            "raw YAML mapping."
        )

    root_key, inner_definition = next(iter(schema_definition.items()))
    if not isinstance(inner_definition, Mapping):
        raise ValueError("Schema definition payload must be a mapping.")

    expectation_suite_name = inner_definition.get(
        "expectation_suite_name", root_key
    )
    return expectation_suite_name, dict(inner_definition)


def get_expectation_suite(schema_definition: Any) -> Any:
    """
    Build an ExpectationSuite instance from the provided schema definition.

    Returns:
        ExpectationSuite: the populated suite ready for validation.

    Raises:
        RuntimeError: if Great Expectations is unavailable.
        ValueError / FileNotFoundError / TypeError: if the schema is invalid.
    """
    ge_imports = _ge_imports()
    if ge_imports is None:
        raise RuntimeError(
            "Great Expectations is required for schema validation but is not installed."
        )

    expectation_suite_name, schema_def = _prepare_schema_definition(schema_definition)
    columns = schema_def.get("columns", [])
    if not isinstance(columns, list):
        raise ValueError("Schema definition must include a list of columns.")

    ExpectationSuite = ge_imports["ExpectationSuite"]
    ExpectationConfiguration = ge_imports["ExpectationConfiguration"]
    suite = ExpectationSuite(name=expectation_suite_name)

    if schema_def.get("order_enforced", False):
        suite.add_expectation_configuration(
            ExpectationConfiguration(
                type="expect_table_columns_to_match_ordered_list",
                kwargs={"column_list": [col["name"] for col in columns]},
            )
        )

    for column_cfg in columns:
        column_name = column_cfg.get("name")
        if not column_name:
            raise ValueError("Each column definition requires a 'name'.")

        dtype = column_cfg.get("dtype")
        if dtype:
            suite.add_expectation_configuration(
                ExpectationConfiguration(
                    type="expect_column_values_to_be_of_type",
                    kwargs={"column": column_name, "type_": dtype},
                )
            )

        nullable = column_cfg.get("nullable")
        if nullable is False:
            suite.add_expectation_configuration(
                ExpectationConfiguration(
                    type="expect_column_values_to_not_be_null",
                    kwargs={"column": column_name},
                )
            )

        if column_cfg.get("unique"):
            suite.add_expectation_configuration(
                ExpectationConfiguration(
                    type="expect_column_values_to_be_unique",
                    kwargs={"column": column_name},
                )
            )

        value_set = column_cfg.get("value_set")
        if value_set is not None:
            suite.add_expectation_configuration(
                ExpectationConfiguration(
                    type="expect_column_values_to_be_in_set",
                    kwargs={"column": column_name, "value_set": value_set},
                )
            )

        range_cfg = column_cfg.get("range")
        if isinstance(range_cfg, dict) and any(
            boundary is not None for boundary in range_cfg.values()
        ):
            range_kwargs = {"column": column_name}
            if range_cfg.get("min") is not None:
                range_kwargs["min_value"] = range_cfg["min"]
            if range_cfg.get("max") is not None:
                range_kwargs["max_value"] = range_cfg["max"]
            suite.add_expectation_configuration(
                ExpectationConfiguration(
                    type="expect_column_values_to_be_between",
                    kwargs=range_kwargs,
                )
            )

    return suite


def run_validation(df: pd.DataFrame, schema_definition: Any) -> Tuple[Any, pd.DataFrame]:
    """
    Validate a DataFrame against the expectation suite and return raw results.

    Args:
        df: The DataFrame to validate.
        schema_definition: Either a mapping describing the expectation suite or
            a filesystem path to the YAML file containing it.

    Returns:
        A tuple of (validation_result, results_dataframe).
        - validation_result is the Great Expectations validation result object.
        - results_dataframe summarises each expectation outcome for easy display.
    """
    ge_imports = _ge_imports()
    if ge_imports is None:
        logging.warning(
            "Great Expectations is not installed; skipping schema validation."
        )
        empty_results = validation_results_to_dataframe(SimpleNamespace(results=[]))
        return SimpleNamespace(success=True, results=[]), empty_results

    context = ge_imports["ge"].get_context()
    suite = get_expectation_suite(schema_definition)
    engine = ge_imports["PandasExecutionEngine"]()
    batch = ge_imports["Batch"](data=df.copy())
    validator = ge_imports["Validator"](
        execution_engine=engine,
        batches=[batch],
        expectation_suite=suite,
        data_context=context,
    )

    validation_result = validator.validate(catch_exceptions=True)
    results_df = validation_results_to_dataframe(validation_result)
    return validation_result, results_df


def validation_results_to_dataframe(validation_result: Any) -> pd.DataFrame:
    """
    Convert a validation result into a tidy DataFrame for downstream consumption.
    """
    results_iterable: Iterable = getattr(validation_result, "results", []) or []
    records = []
    for result in results_iterable:
        if hasattr(result, "to_json_dict"):
            result_payload = result.to_json_dict()
        elif isinstance(result, dict):
            result_payload = result
        else:
            # Fall back to object's __dict__; useful for simple namespace objects.
            result_payload = getattr(result, "__dict__", {})

        expectation_config = result_payload.get("expectation_config", {})
        kwargs = expectation_config.get("kwargs", {})
        statistics = result_payload.get("result", {})
        exception_info = result_payload.get("exception_info", {})

        expectation_type = (
            expectation_config.get("expectation_type")
            or expectation_config.get("type")
        )
        records.append(
            {
                "expectation_type": expectation_type,
                "expectation_description": EXPECTATION_DESCRIPTIONS.get(
                    expectation_type, expectation_type
                ),
                "column": kwargs.get("column"),
                "success": result_payload.get("success"),
                "element_count": statistics.get("element_count"),
                "unexpected_count": statistics.get("unexpected_count"),
                "unexpected_percent": statistics.get("unexpected_percent"),
                "observed_value": statistics.get("observed_value"),
                "details": statistics.get("details"),
                "value_set": kwargs.get("value_set"),
                "min_value": kwargs.get("min_value"),
                "max_value": kwargs.get("max_value"),
                "exception_message": exception_info.get("exception_message"),
            }
        )

    if not records:
        return pd.DataFrame(
            columns=[
                "expectation_type",
                "expectation_description",
                "column",
                "success",
                "element_count",
                "unexpected_count",
                "unexpected_percent",
                "observed_value",
                "details",
                "value_set",
                "min_value",
                "max_value",
                "exception_message",
            ]
        )
    return pd.DataFrame(records)


def summarize_validation_failure(results_df: pd.DataFrame) -> str:
    """
    Produce a concise failure summary used when raising pipeline exceptions.
    """
    if results_df.empty:
        return "Validation failed but no expectation results were returned."

    failed = results_df[~results_df["success"].fillna(False)]
    if failed.empty:
        return "All expectations passed."

    messages = []
    for _, row in failed.head(5).iterrows():
        expectation = row["expectation_type"]
        column = row.get("column")
        exception_message = row.get("exception_message")
        observed = row.get("observed_value")
        message = exception_message or f"Observed: {observed}"
        messages.append(f"{expectation} (column={column}): {message}")
    return "\n".join(messages)

def get_failing_rows(df: pd.DataFrame, validation_result: Any, max_rows: int = 20) -> Dict[str, pd.DataFrame]:
    """
    Extract the actual rows that failed validation for detailed inspection.
    
    Args:
        df: The original DataFrame that was validated
        validation_result: Great Expectations validation result
        max_rows: Maximum number of failing rows to return per expectation
        
    Returns:
        Dictionary mapping expectation descriptions to DataFrames of failing rows
    """
    failing_data = {}
    results_iterable = getattr(validation_result, "results", []) or []
    
    for result in results_iterable:
        if hasattr(result, "to_json_dict"):
            result_payload = result.to_json_dict()
        elif isinstance(result, dict):
            result_payload = result
        else:
            result_payload = getattr(result, "__dict__", {})
        
        # Skip if validation passed
        if result_payload.get("success", True):
            continue
            
        expectation_config = result_payload.get("expectation_config", {})
        kwargs = expectation_config.get("kwargs", {})
        statistics = result_payload.get("result", {})
        column = kwargs.get("column")
        expectation_type = expectation_config.get("expectation_type") or expectation_config.get("type")
        
        if not column or column not in df.columns:
            continue
            
        # Different strategies for different expectation types
        failing_rows = None
        
        if expectation_type == "expect_column_values_to_be_of_type":
            # For type validation, find rows where the column has wrong type
            # This is trickier since pandas may have already coerced types
            unexpected_list = statistics.get("unexpected_list", [])
            if unexpected_list:
                # Find rows with these specific values
                failing_rows = df[df[column].isin(unexpected_list)].head(max_rows)
        
        elif expectation_type == "expect_column_values_to_be_between":
            # For range validation, find values outside the range
            min_val = kwargs.get("min_value")
            max_val = kwargs.get("max_value")
            if min_val is not None or max_val is not None:
                mask = pd.Series([True] * len(df), index=df.index)
                if min_val is not None:
                    mask &= (df[column] >= min_val) | df[column].isna()
                if max_val is not None:
                    mask &= (df[column] <= max_val) | df[column].isna()
                failing_rows = df[~mask].head(max_rows)
        
        elif expectation_type == "expect_column_values_to_be_in_set":
            # For value set validation, find values not in the allowed set
            value_set = kwargs.get("value_set", [])
            if value_set:
                failing_rows = df[~df[column].isin(value_set) & df[column].notna()].head(max_rows)
        
        elif expectation_type == "expect_column_values_to_not_be_null":
            # For null validation, find null values
            failing_rows = df[df[column].isna()].head(max_rows)
        
        elif expectation_type == "expect_column_values_to_be_unique":
            # For uniqueness validation, find duplicate values
            duplicated_mask = df.duplicated(subset=[column], keep=False)
            failing_rows = df[duplicated_mask].head(max_rows)
        
        # If we found failing rows, store them with a descriptive key
        if failing_rows is not None and not failing_rows.empty:
            unexpected_count = statistics.get("unexpected_count", len(failing_rows))
            key = f"{EXPECTATION_DESCRIPTIONS.get(expectation_type, expectation_type)} - {column} ({unexpected_count} failures)"
            failing_data[key] = failing_rows
    
    return failing_data


def print_failing_rows_summary(df: pd.DataFrame, validation_result: Any, max_rows: int = 10):
    """
    Print a detailed summary of rows that failed validation.
    
    Args:
        df: The original DataFrame that was validated
        validation_result: Great Expectations validation result
        max_rows: Maximum number of failing rows to show per expectation
    """
    failing_data = get_failing_rows(df, validation_result, max_rows)
    
    if not failing_data:
        logging.warning("No failing rows found - all validations passed!")
        return
    
    logging.warning(f"Found {len(failing_data)} types of validation failures:")
    
    for expectation_desc, failing_df in failing_data.items():
        logging.warning(f"\n--- {expectation_desc} ---")
        logging.warning(f"Sample of {len(failing_df)} failing rows (showing key columns):")
        
        # Show relevant columns for context - include ID columns and the problematic column
        id_columns = [col for col in df.columns if 'ID' in col.upper() or col.upper() in ['STUDENT_CODE', 'PERSONALIDENTIFIER']]
        problem_column = expectation_desc.split(' - ')[1].split(' (')[0]  # Extract column name
        
        display_columns = []
        display_columns.extend([col for col in id_columns[:2] if col in failing_df.columns])  # Max 2 ID columns
        if problem_column in failing_df.columns and problem_column not in display_columns:
            display_columns.append(problem_column)
        
        # Add a few more context columns if available
        other_cols = [col for col in failing_df.columns if col not in display_columns][:3]
        display_columns.extend(other_cols)
        
        # Display the failing rows
        display_df = failing_df[display_columns] if display_columns else failing_df.head()
        for idx, row in display_df.head(5).iterrows():  # Show max 5 rows per failure type
            row_info = " | ".join([f"{col}: {row[col]}" for col in display_columns])
            logging.warning(f"  Row {idx}: {row_info}")
        
        if len(failing_df) > 5:
            logging.warning(f"  ... and {len(failing_df) - 5} more rows")


