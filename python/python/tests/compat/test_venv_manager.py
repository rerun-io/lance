# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import sys
from typing import Optional

import pytest

from . import venv_manager
from .venv_manager import _lance_namespace_dependency


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("2.0.1", "lance-namespace<0.7"),
        ("4.0.0b1", "lance-namespace<0.7"),
        ("6.0.0b5", "lance-namespace>=0.7.2,<0.8"),
        ("6.0.0", "lance-namespace>=0.7.2,<0.8"),
        ("7.2.0b5", "lance-namespace>=0.8.0,<0.9"),
        ("7.2.0", "lance-namespace>=0.8.0,<0.9"),
        # Self-describing from 8.0.0 on: pinning here would contradict the wheel's
        # own range and make the install unresolvable.
        ("8.0.0b1", None),
        ("8.0.1", None),
        # Deliberately far above any real release: the top bucket is open-ended, so
        # a future version must not silently acquire a pin.
        ("99.0.0", None),
    ],
)
def test_lance_namespace_dependency(version: str, expected: Optional[str]):
    assert _lance_namespace_dependency(version) == expected


def test_persistent_venv_rebuilds_a_marker_without_test_dependencies(
    monkeypatch, tmp_path
):
    version = "15.0.0"
    venv_path = tmp_path / "venv"
    executor = venv_manager.VenvExecutor(version, venv_path, persistent=True)

    def create_python():
        executor.python_path.parent.mkdir(parents=True)
        executor.python_path.touch()

    create_python()
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    (venv_path / ".compat_ref").write_text(f"{version}\n{python_version}")

    installs = []

    def run(cmd, **kwargs):
        if cmd[1:3] == ["-m", "venv"]:
            create_python()
        else:
            installs.append(cmd)

    monkeypatch.delenv("COMPAT_PREBUILT_REF", raising=False)
    monkeypatch.setattr(venv_manager.subprocess, "run", run)
    executor.create()
    assert len(installs) == 1
    assert "numpy" in installs[0]

    venv_manager.VenvExecutor(version, venv_path, persistent=True).create()
    assert len(installs) == 1
