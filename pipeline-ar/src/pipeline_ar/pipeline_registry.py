from pipeline_ar.pipelines.cleaning import pipeline as cleaning_pipeline
from pipeline_ar.pipelines.split import pipeline as split_pipeline
from pipeline_ar.pipelines.feature_engineering import pipeline as feature_engineering_pipeline
from pipeline_ar.pipelines.candidates import pipeline as candidates_pipeline
from pipeline_ar.pipelines.model_input import pipeline as model_pipeline
from pipeline_ar.pipelines.gridsearch import pipeline as gridsearch_pipeline
from pipeline_ar.pipelines.gridsearch.pipeline import (
    create_aaneumf_pipeline as create_gridsearch_aaneumf,
    create_deepfm_pipeline as create_gridsearch_deepfm,
    create_dssm_pipeline as create_gridsearch_dssm,
    create_multirec_pipeline as create_gridsearch_multirec,
)
from pipeline_ar.pipelines.aaneumf import pipeline as aaneumf_pipeline
from pipeline_ar.pipelines.multirec import pipeline as multirec_pipeline
from pipeline_ar.pipelines.multirec_production import pipeline as multirec_production_pipeline
from pipeline_ar.pipelines.dssm import pipeline as dssm_pipeline
from pipeline_ar.pipelines.deepfm import pipeline as deepfm_pipeline
from pipeline_ar.pipelines.drift_data_prep import pipeline as drift_data_prep_pipeline
from pipeline_ar.pipelines.drift_profiling import pipeline as drift_profiling_pipeline
from pipeline_ar.pipelines.drift_detection import pipeline as drift_detection_pipeline
from pipeline_ar.pipelines.multirec_adapted import pipeline as multirec_adapted_pipeline
from pipeline_ar.pipelines.drift_adaptation import pipeline as drift_adaptation_pipeline
from pipeline_ar.pipelines.baseline import create_top_popular_pipeline


def register_pipelines():
    cleaning = cleaning_pipeline.create_pipeline()
    split = split_pipeline.create_pipeline()
    feature_engineering = feature_engineering_pipeline.create_pipeline()
    candidates = candidates_pipeline.create_pipeline()
    model_input = model_pipeline.create_pipeline()
    gridsearch = gridsearch_pipeline.create_pipeline()
    gridsearch_multirec = create_gridsearch_multirec()
    gridsearch_aaneumf = create_gridsearch_aaneumf()
    gridsearch_dssm = create_gridsearch_dssm()
    gridsearch_deepfm = create_gridsearch_deepfm()
    aaneumf = aaneumf_pipeline.create_pipeline()
    multirec = multirec_pipeline.create_pipeline()
    multirec_production = multirec_production_pipeline.create_pipeline()
    dssm = dssm_pipeline.create_pipeline()
    deepfm = deepfm_pipeline.create_pipeline()
    drift_data_prep = drift_data_prep_pipeline.create_pipeline()
    drift_profiling = drift_profiling_pipeline.create_pipeline()
    drift_detection = drift_detection_pipeline.create_pipeline()
    multirec_adapted = multirec_adapted_pipeline.create_pipeline()
    drift_adaptation = drift_adaptation_pipeline.create_pipeline()
    baseline_top_popular = create_top_popular_pipeline()

    data_prep = cleaning + split + feature_engineering + candidates + model_input

    registry = {
        "cleaning": cleaning,
        "split": split,
        "feature_engineering": feature_engineering,
        "candidates": candidates,
        "model_input": model_input,
        "gridsearch": gridsearch,
        "gridsearch_multirec": gridsearch_multirec,
        "gridsearch_aaneumf": gridsearch_aaneumf,
        "gridsearch_dssm": gridsearch_dssm,
        "gridsearch_deepfm": gridsearch_deepfm,
        "aaneumf": aaneumf,
        "multirec": multirec,
        "multirec_production": multirec_production,
        "dssm": dssm,
        "deepfm": deepfm,
        "drift_data_prep": drift_data_prep,
        "drift_profiling": drift_profiling,
        "drift_detection": drift_detection,
        # Production-realistic end-to-end: read fresh batch from catalog and
        # score it with the train-only model (matches the leak-free reference
        # cohort so JSD/STEPD measure clean data drift), then stream auctions
        # through the layered detector. `multirec_production` trains the
        # deployment artefact separately — it does not feed drift detection.
        "drift_full": drift_data_prep + drift_detection,
        # Profiling (retrospective, Webb) emits the calibration that
        # drift_detection's Layer-1 thresholds depend on.
        "drift_complete": drift_profiling + drift_detection,
        "multirec_adapted": multirec_adapted,
        "drift_adaptation": drift_adaptation,
        # Drift-adapted end-to-end: read fresh batch from catalog and score it with the model
        "drift_adapt_verify": drift_detection + multirec_adapted + drift_adaptation,
        "baseline_top_popular": baseline_top_popular,
        "data_prep": data_prep,
        "default": data_prep,
        "__default__": data_prep,
    }

    return registry
