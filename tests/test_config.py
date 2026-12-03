"""Test configuration loading and access behavior.

The tests exercise nested parameter lookup, membership checks and the
configuration-directory property.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# pylint: disable=wrong-import-position
from configuration import make_config

def test_config_get_param_reads_nested_values_and_defaults():
    """Test nested configuration parameter lookup and defaults.

    The test loads a temporary configuration and verifies direct nested access,
    bracket-style access, missing keys, and missing intermediate path segments.
    """
    cfg = make_config()
    assert cfg.get_param("pipeline.random_state") == 42
    assert cfg["pipeline.evaluation.n_splits"] == 3
    assert cfg.get_param("pipeline.missing.key", "fallback") == "fallback"
    assert cfg.get_param("pipeline.random_state.deeper", "fallback") == "fallback"


def test_config_contains_distinguishes_present_and_missing_keys():
    """Test configuration membership for present and missing paths.

    The test checks that section and leaf paths are recognized, while unknown
    sections and paths below existing leaves are reported as absent.
    """
    cfg = make_config()
    assert "pipeline.random_state" in cfg
    assert "pipeline.evaluation" in cfg
    assert "pipeline.missing_key" not in cfg
    assert "missing_section.key" not in cfg
    assert "pipeline.random_state.deeper" not in cfg


def test_config_contains_is_true_for_a_stored_none():
    """Test membership when a stored configuration value is None.

    The test adds an explicit null value and verifies that membership checks
    distinguish a stored key from a missing configuration path.
    """
    cfg = make_config()
    cfg._config["pipeline"]["nothing"] = None  # pylint: disable=protected-access
    assert "pipeline.nothing" in cfg


def test_config_dir_is_a_path():
    """Test the type of the configuration directory property.

    The test verifies that config_dir is returned as a Path object.
    """
    cfg = make_config()
    assert isinstance(cfg.config_dir, Path)
