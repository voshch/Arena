"""Which look Arena's windows get: key, setting, terminal, dark."""

from __future__ import annotations

from pathlib import Path

import pytest
from arena_bringup import defaults, logo, viz_backends


@pytest.fixture(autouse=True)
def env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / ".env"
    path.write_text("")
    monkeypatch.setenv("ARENA_ENV_FILE", str(path))
    for name in ("ARENA_THEME", "ARENA_ANON", "ARENA_TERMINAL_THEME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CI", "true")
    return path


def test_the_key_beats_the_setting_and_the_setting_the_terminal(env_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert logo.theme() == "dark"
    monkeypatch.setenv("ARENA_TERMINAL_THEME", "light")
    assert logo.theme() == logo.theme("auto") == "light"
    env_file.write_text("ARENA_THEME=dark\n")
    assert logo.theme() == "dark"
    assert logo.theme("light") == "light"
    env_file.write_text("ARENA_THEME=auto\n")
    assert logo.theme() == "light"


def test_a_typo_in_the_key_is_refused_and_in_the_setting_ignored(env_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError, match="ligth"):
        defaults.resolve_theme("ligth")
    env_file.write_text("ARENA_THEME=ligth\n")
    assert defaults.resolve_theme() == "dark"
    assert "ARENA_THEME=ligth" in capsys.readouterr().err


@pytest.mark.parametrize("backend", ["rviz", "rerun"])
def test_every_viewer_gets_a_finished_theme(backend: str) -> None:
    for given, theme in (({}, "dark"), ({"theme": "auto"}, "dark"), ({"theme": "light"}, "light")):
        ((_, command),) = viz_backends.viz_commands("/arena/env_0/arena_env_node", 0, {"backend": backend, **given})
        assert f"theme:={theme}" in command
