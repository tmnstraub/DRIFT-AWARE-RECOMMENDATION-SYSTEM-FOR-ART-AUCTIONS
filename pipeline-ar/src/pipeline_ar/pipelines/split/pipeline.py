from kedro.pipeline import Node, Pipeline

from .nodes import temporal_split


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(
                func=temporal_split,
                inputs=["cleaned_hist_data", "params:split"],
                outputs=["train", "val"],
                name="temporal_hist_split",
            ),
        ]
    )
