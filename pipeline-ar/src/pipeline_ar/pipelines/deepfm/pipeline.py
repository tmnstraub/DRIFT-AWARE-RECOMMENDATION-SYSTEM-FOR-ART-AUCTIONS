"""
Pipeline definition for DeepFM training.

Node imports are deferred to avoid importing TensorFlow at Kedro startup.
DeepFM uses TF v1 in a separate venv (.venv_deepfm), so importing its nodes
in the main venv would trigger a C++ mutex deadlock on Apple Silicon.
"""

from kedro.pipeline import Pipeline, node


def _lazy_reduce_text(*args, **kwargs):
    from .nodes import reduce_text_for_deepfm
    return reduce_text_for_deepfm(*args, **kwargs)


def _lazy_build_datasets(*args, **kwargs):
    from .nodes import build_deepfm_datasets
    return build_deepfm_datasets(*args, **kwargs)


def _lazy_train(*args, **kwargs):
    from .nodes import train_deepfm_model
    return train_deepfm_model(*args, **kwargs)


def _lazy_score_eval(*args, **kwargs):
    from .nodes import score_deepfm_eval
    return score_deepfm_eval(*args, **kwargs)


def _lazy_evaluate(*args, **kwargs):
    from .nodes import evaluate_deepfm_model
    return evaluate_deepfm_model(*args, **kwargs)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            node(
                func=_lazy_reduce_text,
                inputs=["train_model_input_encoded", "val_model_input_encoded", "params:deepFM"],
                outputs=["deepfm_train_reduced", "deepfm_val_reduced", "deepfm_text_reducer"],
                name="deepfm_reduce_text",
            ),
            node(
                func=_lazy_build_datasets,
                inputs=["deepfm_train_reduced", "deepfm_val_reduced", "params:deepFM"],
                outputs=["deepfm_train_data", "deepfm_val_data", "deepfm_feature_mapping"],
                name="deepfm_build_datasets",
            ),
            node(
                func=_lazy_train,
                inputs=["deepfm_train_data", "deepfm_val_data", "deepfm_feature_mapping", "params:deepFM"],
                outputs=["deepfm_model_artifact", "deepfm_training_history"],
                name="deepfm_train_model",
            ),
            node(
                func=_lazy_score_eval,
                inputs=[
                    "deepfm_model_artifact",
                    "deepfm_feature_mapping",
                    "val_eval_model_input_encoded",
                    "deepfm_text_reducer",
                    "params:deepFM",
                ],
                outputs="deepfm_val_predictions",
                name="deepfm_score_eval",
            ),
            node(
                func=_lazy_evaluate,
                inputs=["deepfm_model_artifact", "deepfm_training_history", "deepfm_val_predictions", "params:deepFM"],
                outputs=["deepfm_metrics", "deepfm_mlflow_info"],
                name="deepfm_evaluate",
            ),
        ]
    )
