"""Baseline pipeline definitions (TopPopular)."""

from kedro.pipeline import Pipeline, node, pipeline

from .nodes import (
    compute_category_popularity,
    evaluate_baseline,
    score_top_popular,
)


def create_top_popular_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        [
            node(
                func=compute_category_popularity,
                inputs=["train_model_input", "params:baseline"],
                outputs="category_popularity",
                name="compute_category_popularity",
            ),
            node(
                func=score_top_popular,
                inputs=[
                    "val_eval_model_input",
                    "category_popularity",
                    "params:baseline",
                ],
                outputs="top_popular_val_predictions",
                name="score_top_popular",
            ),
            node(
                func=evaluate_baseline,
                inputs=["top_popular_val_predictions", "params:baseline"],
                outputs=["top_popular_metrics", "top_popular_mlflow_info"],
                name="evaluate_top_popular",
            ),
        ]
    )
