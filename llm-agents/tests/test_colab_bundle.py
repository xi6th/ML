"""Tests for make_colab_bundle.py: the bundle is self-contained and safe, and the notebook is valid and consistent."""
import ast
import json
import re
import subprocess
import sys
import zipfile

import pytest

import make_colab_bundle as mb


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("colab")
    bundle = mb.build_bundle(out=out)
    nb = out / "nb.ipynb"
    nb.write_text(json.dumps(mb.notebook()), "utf-8")
    return bundle, nb


def test_the_bundle_holds_exactly_the_listed_files_and_nothing_secret(built):
    names = zipfile.ZipFile(built[0]).namelist()
    assert sorted(names) == sorted(mb.FILES)
    banned = (".env", ".venv", "checkpoints", "wikipedia", "distill_qa", "__pycache__", ".safetensors", ".pt", ".db", ".git")
    assert not [n for n in names if any(b in n for b in banned)]
    assert built[0].stat().st_size < 20_000_000


def test_the_bundle_works_on_its_own_in_a_fresh_folder(built, tmp_path):
    zipfile.ZipFile(built[0]).extractall(tmp_path)
    probe = ("import tool_calling as tc, finetune_tools, train_colab, eval_tools;"
             "n=len(tc.agent_tool_defs('wins')); c=len(tc.compact_tools(tc.agent_tool_defs('tasks')));"
             "print('ok', n, c, tc.DATA_DIR)")
    res = subprocess.run([sys.executable, "-c", probe], cwd=tmp_path, capture_output=True, text=True, timeout=120, env={"PATH": "/usr/bin", "HOME": str(tmp_path)})
    assert res.returncode == 0 and res.stdout.startswith("ok 10 19"), res.stderr[-400:]
    assert str(tmp_path) in res.stdout  # it read the data files from the bundle, not from somewhere else


def test_the_notebook_is_valid_and_its_code_parses(built):
    nb = json.loads(built[1].read_text())
    assert nb["nbformat"] == 4 and nb["metadata"]["accelerator"] == "GPU" and len(nb["cells"]) >= 10
    for cell in nb["cells"]:
        assert isinstance(cell["source"], list) and all(isinstance(line, str) for line in cell["source"])
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            python = "".join(line for line in cell["source"] if not line.lstrip().startswith("!"))  # shell lines are not Python
            ast.parse(python)


def test_every_shell_command_in_the_notebook_runs_a_script_in_the_bundle_with_real_options(built):
    nb = json.loads(built[1].read_text())
    shell = [line.strip() for c in nb["cells"] if c["cell_type"] == "code" for line in c["source"] if line.lstrip().startswith("!python")]
    assert len(shell) == 2
    ap_train, ap_eval = [open(mb.ROOT / f).read() for f in ("train_colab.py", "eval_tools.py")]
    for line in shell:
        script = re.search(r"!python (\S+\.py)", line).group(1)
        assert script in mb.FILES
        source = ap_train if script == "train_colab.py" else ap_eval
        for option in re.findall(r"(--[a-z0-9-]+)", line):
            assert f'"{option}"' in source, f"{script} has no {option}"
    assert "{MODEL}" in shell[0] and "{EPOCHS}" in shell[0]
    defined = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "MODEL =" in defined and "EPOCHS =" in defined
