"""
This is a boilerplate pipeline 'cleaning'
generated using Kedro 1.0.0
"""
import logging

from pipeline_ar.utils.cleaning_utils import CleaningService
from pipeline_ar.utils import run_validation, summarize_validation_failure


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def cleaning_hist(df, params):
    service = CleaningService(params)
    return service.apply(df)

def validate_cleaned_data(df, schema_definition):
    """Validate the cleaned dataset using Great Expectations and return the results DataFrame."""
    validation_result, validation_df = run_validation(df, schema_definition)
    success = getattr(validation_result, "success", False)
    if not success:
        summary = summarize_validation_failure(validation_df)
        logger.warning(
            "Great Expectations validation reported failures for the cleaned dataset. "
            "First issues:\n%s",
            summary,
        )
    else:
        logger.info(
            "Great Expectations validation succeeded for cleaned dataset with %d expectations.",
            len(validation_df),
        )
    return validation_df
