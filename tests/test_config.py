from pathlib import Path

from weapon_detector.config import AppConfig, load_config


def test_defaults_load_without_a_file():
    cfg = load_config(path=None)
    assert cfg.classes == ["Weapon"]
    assert 0 < cfg.confidence_threshold < 1
    assert Path(cfg.weights_path).is_absolute()


def test_overrides_take_precedence():
    cfg = load_config(overrides={"confidence_threshold": 0.9, "source": "my_video.mp4"})
    assert cfg.confidence_threshold == 0.9
    assert cfg.source == "my_video.mp4"


def test_none_overrides_are_ignored():
    cfg = load_config(overrides={"confidence_threshold": None})
    assert cfg.confidence_threshold == AppConfig().confidence_threshold


def test_resolved_expands_user_and_makes_absolute(tmp_path):
    cfg = AppConfig(weights_path="~/somewhere.weights").resolved()
    assert "~" not in cfg.weights_path
    assert Path(cfg.weights_path).is_absolute()
