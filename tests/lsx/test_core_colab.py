"""Unit tests for `lsx.core.colab` — no live Colab credentials or VMs required."""
from __future__ import annotations

import ast
import pathlib
import subprocess

import pytest

from lsx.core import colab


def test_config_validates_accelerators_and_auth():
    cfg = colab.ColabConfig(gpu="a100", high_mem=True, auth="adc")
    assert cfg.gpu == "A100"
    assert cfg.accel_flags() == ["--gpu", "A100", "--high-mem"]
    assert cfg.base_cmd() == ["colab", "--auth", "adc"]

    with pytest.raises(ValueError, match="Unsupported gpu"):
        colab.ColabConfig(gpu="B200")
    with pytest.raises(ValueError, match="Unsupported tpu"):
        colab.ColabConfig(tpu="v4")
    with pytest.raises(ValueError, match="at most one"):
        colab.ColabConfig(gpu="T4", tpu="V5E1")
    with pytest.raises(ValueError, match="Unsupported auth"):
        colab.ColabConfig(auth="magic")


def test_run_ephemeral_rejects_missing_script_before_calling_cli(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(a))
    with pytest.raises(FileNotFoundError):
        colab.run_ephemeral(tmp_path / "does_not_exist.py")
    assert called == []


def test_run_ephemeral_uses_devnull_and_passes_flags(monkeypatch, tmp_path):
    script = tmp_path / "job.py"
    script.write_text("print('ok')\n")
    seen = []

    def fake_run(cmd, **kw):
        seen.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    cfg = colab.ColabConfig(gpu="L4", auth="adc", config_path=tmp_path / "scratch.json")
    res = colab.run_ephemeral(script, ["--foo", "1"], cfg=cfg, session_name="test-s1")

    assert res.returncode == 0
    assert res.stdout == "ok\n"
    cmd, kw = seen[0]
    assert kw["stdin"] is subprocess.DEVNULL
    assert cmd == [
        "colab", "--auth", "adc", "--config", str(tmp_path / "scratch.json"),
        "run", "-s", "test-s1", "--gpu", "L4", str(script), "--foo", "1",
    ]


def test_run_session_job_always_stops_vm_even_on_exec_failure(monkeypatch, tmp_path):
    script = tmp_path / "train.py"
    script.write_text("raise RuntimeError('boom')\n")
    data = tmp_path / "grid.json"
    data.write_text("{}")
    calls: list[list[str]] = []

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        if "exec" in cmd:
            assert "input" in kw and "subprocess.Popen" in kw["input"]
            assert "--timeout" in cmd
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom")
        assert kw["stdin"] is subprocess.DEVNULL
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    cfg = colab.ColabConfig(gpu="A100", auth="adc")
    with pytest.raises(colab.ColabError, match="boom"):
        colab.run_session_job(
            script,
            cfg=cfg,
            session_name="s-fail",
            uploads=[(data, "/content/grid.json")],
            downloads=[("/content/out.json", tmp_path / "out.json")],
        )

    subcommands = [c[3] for c in calls]
    assert subcommands[0] == "new"
    assert "exec" in subcommands
    assert subcommands[-1] == "stop"
    assert calls[-1][-2:] == ["-s", "s-fail"]


def test_run_session_job_downloads_and_stops_cleanly(monkeypatch, tmp_path):
    script = tmp_path / "run.py"
    script.write_text("print('done')\n")
    calls: list[list[str]] = []

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="done\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    cfg = colab.ColabConfig(gpu="T4", auth="adc")
    out_dst = tmp_path / "nested" / "result.json"
    res = colab.run_session_job(
        script,
        cfg=cfg,
        session_name="s-ok",
        packages=["pyyaml"],
        downloads=[("/content/result.json", out_dst)],
    )
    assert res.returncode == 0
    assert res.downloaded == (out_dst,)
    assert out_dst.parent.is_dir()
    subcommands = [c[3] for c in calls]
    assert subcommands == ["new", "install", "upload", "exec", "download", "stop"]


def test_collect_runtime_provenance_schema(tmp_path):
    f = tmp_path / "g.json"
    f.write_text('{"x": 1}')
    prov = colab.collect_runtime_provenance(
        model_id="tiny/test",
        dtype="float32",
        device="cpu",
        model_revision="abc123",
        grid_path=f,
    )
    assert prov["model_id"] == "tiny/test"
    assert prov["model_revision"] == "abc123"
    assert prov["dtype"] == "float32"
    assert prov["device"] == "cpu"
    assert len(prov["grid_sha256"]) == 64
    assert {"torch", "transformers", "numpy"} <= set(prov["versions"])


def test_colab_module_never_imports_research_lines():
    src = pathlib.Path(colab.__file__).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "narrative" not in node.module
            assert "shame_axis" not in node.module
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "narrative" not in alias.name
                assert "shame_axis" not in alias.name
