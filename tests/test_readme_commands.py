"""Every option shown in the README usage blocks must exist in the scripts."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_evaluation, run_training  # noqa: E402


def _readme_flags(script_name):
    text = (ROOT / "README.md").read_text()
    blocks = re.findall(r"```bash\n(.*?)```", text, flags=re.S)
    cmd = next(b for b in blocks if script_name in b).replace("\\\n", " ")
    return re.findall(r"(--[a-z][a-z-]*)", cmd)


@pytest.mark.parametrize("module,script", [
    (run_training, "run_training.py"),
    (run_evaluation, "run_evaluation.py"),
])
def test_readme_flags_are_accepted(module, script, monkeypatch):
    flags = _readme_flags(script)
    assert flags
    known = set()
    parser_holder = {}

    import argparse
    orig = argparse.ArgumentParser.parse_args

    def capture(self, *a, **k):
        parser_holder["p"] = self
        return orig(self, [])

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    module.parse_args()
    for action in parser_holder["p"]._actions:
        known.update(action.option_strings)
    unknown = [f for f in flags if f not in known]
    assert not unknown, f"README documents unknown options for {script}: {unknown}"
