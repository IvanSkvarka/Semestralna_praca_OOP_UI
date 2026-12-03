"""Test data loading, analysis, and preprocessing behavior.

The tests use small synthetic CSV and dataframe inputs. They verify loading,
exploratory analysis, duplicate and constant-column removal, transformations,
grouping, and protection against unintended dataframe mutation.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# pylint: disable=wrong-import-position
from data_handling.data_loader import DataLoader
from data_handling.eda_analyzer import EDAnalyzer
from data_handling.preprocessor import Preprocessor
from configuration import make_config, make_raw_df, prepare, FEATURES, TARGETS


# ----- DataLoader -----
def test_data_loader_loads_csv():
    """Test successful CSV loading and data exposure.

    The test writes the synthetic dataframe and checks dimensions, configured
    columns, target data, and indexed feature access after loading.
    """
    cfg = make_config()
    raw = make_raw_df()
    raw.to_csv(cfg["settings.paths.raw_data"], index=False)
    loader = DataLoader(cfg)
    df = loader()
    assert len(loader) == len(df) == len(raw)
    assert loader.feature_columns == FEATURES
    assert list(loader.target_data.columns) == TARGETS
    assert loader["rpm"].equals(raw["rpm"])


# ----- EDA -----
def test_eda_analyzer_reports():
    """Test exploratory-data-analysis reports.

    The test checks row, duplicate, missing, constant, statistical, and
    correlation results.
    """
    cfg = make_config()
    analyzer = EDAnalyzer(cfg)
    report, stats, correlations = analyzer(make_raw_df())
    assert report["num_rows"] == 49
    assert report["duplicate_rows"] == 1
    assert report["total_missing"] == 0
    assert report["constant_columns"] == ["constant_col"]
    assert "rpm" in stats.index
    assert correlations.shape[0] == correlations.shape[1]
    assert analyzer.quality_report is report

def test_eda_analyzer_plots_features_when_they_are_not_configured():
    """Test EDA plots when `data.feature_columns` is empty.

    The test leaves the feature columns unconfigured, as DataLoader allows, enables
    plotting and verifies that the feature distributions are still rendered.
    """
    cfg = make_config()
    cfg._config["data"]["feature_columns"] = []  # pylint: disable=protected-access
    cfg._config["pipeline"]["eda"]["generate_plots"] = True  # pylint: disable=protected-access
    cfg._config["visualization"] = {  # pylint: disable=protected-access
        "exportable": False, "show_plots": False, "dpi": 50, "width_pt": 400,
    }
    EDAnalyzer(cfg)(make_raw_df())

    figures = Path(cfg["settings.paths.figures_dir"]) / "eda"
    assert (figures / "feature_columns_histplot.png").is_file()
    assert (figures / "target_columns_histplot.png").is_file()


# ----- Preprocessor -----


def test_preprocessor_removes_duplicates_constants_and_other_targets():
    """Test duplicate, constant, and target-column removal.

    The test preprocesses the synthetic dataframe and verifies duplicate-row
    removal, unchanged input size assumptions, output dimensions, and removal
    of constant features and nonselected targets.
    """
    raw = make_raw_df()
    features, target, groups = Preprocessor(make_config())(raw)
    assert len(raw) == 49
    assert len(features) == len(target) == len(groups) == 48
    for column in ("constant_col", "epsilon_p50", "k_p50"):
        assert column not in features.columns


def test_preprocessor_applies_log10_only_to_configured_columns():
    """Test configured base-10 logarithmic transformations.

    The test verifies that configured feature and target columns are transformed
    while an unconfigured numeric feature remains unchanged.
    """
    features, target, _ = prepare(make_config())
    raw = make_raw_df().drop_duplicates().reset_index(drop=True)
    assert np.allclose(features["rpm"], np.log10(raw["rpm"]))
    assert np.allclose(features["volume"], np.log10(raw["volume"]))
    assert np.allclose(features["n_impeller"], raw["n_impeller"])
    assert np.allclose(target, np.log10(raw["epsilon_p50"]))


def test_preprocessor_groups_follow_the_group_columns():
    """Test generation of preprocessor group identifiers.

    The test verifies that the configured grouping fields create six groups and
    that every group contains eight processed observations.
    """
    _, _, groups = prepare(make_config())
    assert groups.nunique() == 6
    assert (groups.value_counts() == 8).all()


def test_preprocessor_does_not_modify_its_input():
    """Test that preprocessing leaves the source dataframe unchanged.

    The test saves a complete copy of the input dataframe, runs preprocessing,
    and compares the original and copy with pandas dataframe assertions.
    """
    raw = make_raw_df()
    before = raw.copy()
    Preprocessor(make_config())(raw)
    pd.testing.assert_frame_equal(raw, before)
