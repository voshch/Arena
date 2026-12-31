"""The version in the logo, and pages without the brand."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from arena_bringup import branding, defaults


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _git(tmp_path, "init", "-q", "-b", "feature/x")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "x")
    monkeypatch.setenv("ARENA_DIR", str(tmp_path))
    return tmp_path


def test_head_reads_loose_packed_and_detached_checkouts(checkout: Path) -> None:
    commit = _git(checkout, "rev-parse", "HEAD")[:9]
    assert branding.head() == ("feature/x", commit)
    _git(checkout, "pack-refs", "--all")
    assert branding.head() == ("feature/x", commit)
    _git(checkout, "checkout", "-q", "--detach")
    assert branding.head() == ("", commit)
    assert branding.version() == commit


def test_head_reads_a_linked_worktree(checkout: Path, monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    linked = tmp_path_factory.mktemp("linked") / "tree"
    _git(checkout, "worktree", "add", "-q", "-b", "other", str(linked))
    monkeypatch.setenv("ARENA_DIR", str(linked))
    assert branding.head() == ("other", _git(checkout, "rev-parse", "HEAD")[:9])


def test_head_without_a_checkout_is_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARENA_DIR", str(tmp_path / "none"))
    assert branding.version() == ""


def test_a_page_without_brand_has_a_neutral_title() -> None:
    page = b"<html><head><!-- brand --><title>Arena Benchmarks</title><!-- /brand --></head><body><!-- brand -->\n<svg/><!-- /brand -->kept</body></html>"
    plain = branding.without_brand(page)
    assert b"Arena" not in plain
    assert b"<svg/>" not in plain
    assert b"<title>Benchmarks</title>" in plain
    assert b"kept" in plain


def test_an_unclear_anon_setting_hides_and_an_unclear_key_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ARENA_WS_DIR", str(tmp_path))
    monkeypatch.setenv("ARENA_ENV_FILE", str(tmp_path / ".env"))
    monkeypatch.delenv("ARENA_ANON", raising=False)
    (tmp_path / ".env").write_text("ARENA_ANON=yes\n")
    assert defaults.resolve_anon()
    assert "ARENA_ANON=yes" in capsys.readouterr().err
    assert not defaults.resolve_anon("false")
    with pytest.raises(ValueError, match="anon:=maybe"):
        defaults.resolve_anon("maybe")
