"""
This is a boilerplate pipeline 'cleaning'
generated using Kedro 1.0.0
"""

from kedro.pipeline import Node, Pipeline  # noqa

from .nodes import cleaning_hist, validate_cleaned_data


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(
                func=cleaning_hist,
                inputs=["hist_data", "params:cleaning"],
                outputs="cleaned_hist_data",
                name="hist_cleaning",
            ),
            Node(
                func=validate_cleaned_data,
                inputs=["cleaned_hist_data", "cleaned_hist_data_schema"],
                outputs="cleaned_hist_gx_results",
                name="validate_cleaned_data",
            ),
        ]
    )
