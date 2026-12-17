from __future__ import annotations

import pytest

from cli.serve_ui import require_supported_python


def test_serve_ui_rejects_unsupported_python_with_actionable_message():
    with pytest.raises(SystemExit, match=r"requires Python 3\.11.*conda create"):
        require_supported_python((3, 9, 23))


def test_serve_ui_accepts_supported_python():
    require_supported_python((3, 11, 0))
