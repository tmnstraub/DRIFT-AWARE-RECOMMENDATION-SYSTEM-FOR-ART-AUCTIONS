"""Per-model gridsearch pipelines (multirec / aaneumf / dssm / deepfm).

Exposes one factory per model plus a `create_pipeline` that returns the
union — the default `gridsearch` registry entry runs all four. The
``pipeline_registry`` also exposes each per-model factory individually as
``gridsearch_<model>``.
"""

from kedro.pipeline import Pipeline, node

from .nodes import (
    run_aaneumf_gridsearch,
    run_deepfm_gridsearch,
    run_dssm_gridsearch,
    run_multirec_gridsearch,
    update_model_comparison,
)


def _make_pipeline(
    model_key: str,
    runner,
    params_namespace: str,
) -> Pipeline:
    return Pipeline(
        [
            node(
                func=runner,
                inputs=[
                    "train_model_input",
                    "val_model_input",
                    f"params:{params_namespace}",
                    "params:gridsearch",
                ],
                outputs=[
                    f"gridsearch_{model_key}_best_model",
                    f"gridsearch_{model_key}_best_metrics",
                    f"gridsearch_{model_key}_results",
                ],
                name=f"run_{model_key}_gridsearch",
            ),
            node(
                func=update_model_comparison,
                inputs=[
                    f"gridsearch_{model_key}_best_metrics",
                    "model_comparison_results_existing",
                ],
                outputs=f"model_comparison_results_{model_key}",
                name=f"update_model_comparison_{model_key}",
            ),
        ]
    )


def create_multirec_pipeline(**kwargs) -> Pipeline:
    return _make_pipeline("multirec", run_multirec_gridsearch, "multirec")


def create_aaneumf_pipeline(**kwargs) -> Pipeline:
    return _make_pipeline("aaneumf", run_aaneumf_gridsearch, "aaneumf")


def create_dssm_pipeline(**kwargs) -> Pipeline:
    return _make_pipeline("dssm", run_dssm_gridsearch, "dssm")


def create_deepfm_pipeline(**kwargs) -> Pipeline:
    return _make_pipeline("deepfm", run_deepfm_gridsearch, "deepFM")


def create_pipeline(**kwargs) -> Pipeline:
    return (
        create_multirec_pipeline()
        + create_aaneumf_pipeline()
        + create_dssm_pipeline()
        + create_deepfm_pipeline()
    )
