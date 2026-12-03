"""Test model tuning and evaluation behavior.

The tests cover tuner wrapping rules, metric sets, out-of-fold predictions,
comparison reports, and nested validation outputs.
"""

import json
import sys
from pathlib import Path

from sklearn.model_selection import GridSearchCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# pylint: disable=wrong-import-position
from evaluation.evaluator import Evaluator, Metrics
from evaluation.tuner import HyperparameterTuner
from models.gradientboosting_model import GradientBoostingModel
from models.logloglinear_model import LogLogLinearModel
from models.meanbaseline_model import MeanBaselineModel
from configuration import make_config, prepare

# ----- Tuner -----
def test_tuner_wraps_only_models_with_a_grid():
    """Test model wrapping by the hyperparameter tuner.

    The test supplies one baseline model and one tunable model, then verifies
    that only the configured gradient-boosting model becomes a GridSearchCV
    wrapper while the other model remains unchanged.
    """
    cfg = make_config()
    models = HyperparameterTuner(cfg)([MeanBaselineModel(cfg), GradientBoostingModel(cfg)])
    assert isinstance(models[0], MeanBaselineModel)
    assert isinstance(models[1], GridSearchCV)


# ----- Metrics -----
def test_metrics_instances_are_independent():
    """Test that each Metrics object keeps its own metric set.

    The test creates metrics for the log10 target and for the plain target and
    verifies that the second one does not change the first, which would happen
    if the instances were shared.
    """
    logged, plain = Metrics(log_target=True), Metrics(log_target=False)
    assert logged is not plain
    assert logged.main_metric == "r2_log10"
    assert plain.main_metric == "r2"
    assert "rmse_orig" in logged.funcs and "rmse_orig" not in plain.funcs


# ----- Evaluator -----

# ----- Evaluator -----


def test_evaluator_comparison_table_and_out_of_fold_predictions():
    """Test comparison results and out-of-fold prediction storage.

    The test compares baseline and linear models, checks ranking and metric
    columns, and verifies prediction and true-target result shapes and values.
    """
    cfg = make_config()
    features, target, groups = prepare(cfg)
    evaluator = Evaluator(cfg)
    table = evaluator([MeanBaselineModel(cfg), LogLogLinearModel(cfg)], features, target, groups)

    assert list(table.index) == ["LogLogLinearModel", "MeanBaselineModel"]
    for column in ("r2_log10", "rmse_orig", "r2_log10_mean", "r2_log10_std"):
        assert column in table.columns
    assert table.loc["LogLogLinearModel", "r2_log10"] > table.loc["MeanBaselineModel", "r2_log10"]
    assert evaluator.predictions.shape == (len(features), 2)
    assert not evaluator.predictions.isna().any().any()
    assert evaluator.y_true.equals(target)


def test_nested_cross_validation_saves_reports():
    """Test nested cross-validation report generation.

    The test runs tuning and evaluation with report saving enabled, then verifies
    the summary JSON and best-parameter JSON files and their contents.
    """
    cfg = make_config(save_reports=True)
    features, target, groups = prepare(cfg)
    models = HyperparameterTuner(cfg)([MeanBaselineModel(cfg), GradientBoostingModel(cfg)])
    table = Evaluator(cfg)(models, features, target, groups)

    assert set(table.index) == {"MeanBaselineModel", "GradientBoostingModel"}
    report_dir = Path(cfg["settings.paths.output_dir"]) / "evaluation"
    assert (report_dir / "evaluation_summary.json").is_file()
    with open(report_dir / "GridSearchCV_best_params.json", encoding="utf-8") as file:
        best_params = json.load(file)
    assert list(best_params) == ["GradientBoostingModel"]
    assert len(best_params["GradientBoostingModel"]) == 3
    for params in best_params["GradientBoostingModel"]:
        assert set(params) == {"n_estimators", "max_depth"}
