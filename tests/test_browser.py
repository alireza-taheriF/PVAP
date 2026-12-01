"""The interview page in real headless Chrome (skipped where Chrome is not installed)."""

from __future__ import annotations

import asyncio
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))


@pytest.mark.skipif(not (shutil.which("google-chrome") or shutil.which("chromium")), reason="needs Chrome")
def test_interview_page_in_chrome(tmp_path) -> None:
    import browser_check

    code = asyncio.run(browser_check.main_async(Namespace(shots=str(tmp_path), seconds=60)))
    assert code == 0
