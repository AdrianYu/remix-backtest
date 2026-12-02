"""Which code is this: the version and the commit the package was cut from."""
import re
from pathlib import Path

import remix_backtest
from remix_backtest import _commit, build_info

ROOT = Path(__file__).resolve().parents[1]


def test_a_copy_cut_from_a_commit_s_archive_reports_that_commit(monkeypatch):
    """git writes the commit into `_commit.py` as it makes the archive; the package then knows it wherever it is
    installed from, a file inside another application's release included."""
    monkeypatch.setattr(_commit, "COMMIT", "0123456789abcdef0123456789abcdef01234567")
    assert build_info() == {"package": "remix-backtest", "version": remix_backtest.__version__, "commit": "0123456789abcdef0123456789abcdef01234567"}


def test_a_checkout_does_not_claim_a_commit_it_cannot_know(monkeypatch):
    monkeypatch.setattr(_commit, "COMMIT", "$Format:%H$")  # the placeholder, as it stands in a checkout
    info = build_info()
    assert info["package"] == "remix-backtest" and info["version"] == remix_backtest.__version__
    assert info["commit"] is None or re.fullmatch(r"[0-9a-f]{40}", info["commit"])  # None, or what pip recorded for a pinned install


def test_anything_that_is_not_a_commit_hash_is_not_reported_as_one(monkeypatch):
    for junk in ("", "main", "59b1ec7", "0123456789ABCDEF0123456789ABCDEF01234567", "0123456789abcdef0123456789abcdef01234567\n"):
        monkeypatch.setattr(_commit, "COMMIT", junk)
        assert build_info()["commit"] != junk


def test_git_is_told_to_write_the_commit_into_the_archive():
    """Without this line a commit's archive would ship the placeholder, and every pinned install would report no commit."""
    assert "remix_backtest/_commit.py export-subst" in (ROOT / ".gitattributes").read_text().splitlines()
    assert 'COMMIT = "$Format:%H$"' in (ROOT / "remix_backtest" / "_commit.py").read_text()


def test_the_version_is_the_same_in_the_package_and_its_metadata():
    declared = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    assert declared == remix_backtest.__version__
