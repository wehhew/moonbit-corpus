"""Cross-platform wheel packaging, source-first invariant, and read-only site-packages tests."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile

import pytest

from mbcorpus import _resources
from mbcorpus.io_utils import force_rmtree, write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge
from mbcorpus.rl_verifier.reward_server import RewardVerifierConfig

WORKTREE_ROOT = Path(__file__).resolve().parents[1]


def _make_tree_readonly(root: Path) -> None:
    """Mark all files (and directories on POSIX) under `root` read-only."""
    all_dirs: list[Path] = []
    for dirpath, _dirnames, filenames in os.walk(root, topdown=False):
        dpath = Path(dirpath)
        all_dirs.append(dpath)
        for fname in filenames:
            fpath = dpath / fname
            try:
                os.chmod(fpath, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
            except OSError:
                pass
    if sys.platform != "win32":
        for dpath in all_dirs:
            try:
                os.chmod(dpath, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
            except OSError:
                pass


def test_source_first_invariant_prefers_live_mbt_core_over_bundled_wasm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_bundled = tmp_path / "fake_bundled_main.wasm"
    fake_bundled.write_bytes(b"\x00asm\x01\x00\x00\x00")
    monkeypatch.setattr("mbcorpus.mbt_bridge.get_bundled_mbt_core_wasm", lambda: fake_bundled)

    # 1. Live source checkout with `mbt_core/moon.mod` MUST ignore bundled wasm and use local build.
    bridge_src = MbtCoreBridge(repo_root=WORKTREE_ROOT)
    built_path = bridge_src.ensure_built()
    assert built_path != fake_bundled
    assert WORKTREE_ROOT / "mbt_core" in built_path.parents

    # 2. Wheel-like root WITHOUT `mbt_core/moon.mod` MUST fall back to bundled wasm without invoking moon build.
    wheel_like_root = tmp_path / "site_pkg_root"
    wheel_like_root.mkdir()
    bridge_wheel = MbtCoreBridge(repo_root=wheel_like_root)
    fallback_path = bridge_wheel.ensure_built()
    assert fallback_path == fake_bundled


def test_readonly_configs_and_unwritable_repo_never_writes_to_configs_or_site_packages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ro_root = tmp_path / "readonly_install"
    ro_configs = ro_root / "configs"
    ro_configs.mkdir(parents=True)
    write_text_lf_nobom(
        ro_configs / "pipeline.yaml",
        (
            "paths:\n"
            '  wasm_policy_file: "configs/empty_wasm_policy.json"\n'
            '  work_pool_dir: "data/work_pool"\n'
            "sandbox:\n"
            "  worker_pool_size: 1\n"
        ),
    )
    _make_tree_readonly(ro_root)
    try:
        # 1. `from_yaml()` with non-checkout / unwritable root resolves `wasm_policy_file` via `_resources`
        #    and falls back relative `work_pool_dir` to `tempfile.gettempdir() / "mbcorpus_work_pool"`.
        cfg = RewardVerifierConfig.from_yaml(
            config_path=ro_configs / "pipeline.yaml",
            repo_root=ro_root,
        )
        assert cfg.wasm_policy_path.is_file()
        assert json.loads(cfg.wasm_policy_path.read_text(encoding="utf-8")) == {}
        assert cfg.pool_dir is not None
        expected_temp_base = (Path(tempfile.gettempdir()) / "mbcorpus_work_pool").resolve()
        assert expected_temp_base in cfg.pool_dir.parents

        # 2. `get_empty_wasm_policy_path()` fallback never writes into `configs/` when config is absent.
        monkeypatch.setattr(
            _resources,
            "get_config_path",
            lambda _name: (_ for _ in ()).throw(FileNotFoundError("simulated missing config")),
        )
        fallback_policy = _resources.get_empty_wasm_policy_path()
        assert fallback_policy.is_file()
        assert json.loads(fallback_policy.read_text(encoding="utf-8")) == {}
        assert ro_configs not in fallback_policy.parents
        # Persistent across calls (not destroyed after context exit)
        assert _resources.get_empty_wasm_policy_path() == fallback_policy
        assert fallback_policy.is_file()
    finally:
        force_rmtree(ro_root)


def test_vllm_eval_worker_packaged_module_and_script_wrapper() -> None:
    from mbcorpus.export import vllm_eval_worker as pkg_worker

    # Packaged module CLI works via `python -m`
    proc = subprocess.run(
        [sys.executable, "-m", "mbcorpus.export.vllm_eval_worker", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--input-jsonl" in proc.stdout

    # Legacy `scripts/vllm_eval_worker.py` remains a thin forwarding wrapper
    wrapper_path = WORKTREE_ROOT / "scripts" / "vllm_eval_worker.py"
    assert wrapper_path.is_file()
    spec = importlib.util.spec_from_file_location("vllm_eval_worker_wrapper", wrapper_path)
    assert spec is not None and spec.loader is not None
    wrapper_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper_mod)
    assert wrapper_mod.main is pkg_worker.main
    assert wrapper_mod._resolve_lora_rank is pkg_worker._resolve_lora_rank
    assert wrapper_mod._truncate_prompts_to_budget is pkg_worker._truncate_prompts_to_budget


def test_isolated_wheel_build_install_and_readonly_site_packages_e2e(tmp_path: Path) -> None:
    uv_bin = shutil.which("uv")
    assert uv_bin is not None, "Expected `uv` on PATH for wheel build & isolated venv verification"

    dist_dir = tmp_path / "dist"
    venv_dir = tmp_path / "wheel_venv"
    outside_cwd = tmp_path / "outside_cwd"
    outside_cwd.mkdir(parents=True)

    try:
        # 1. Build self-contained wheel via Hatch custom build hook
        build_proc = subprocess.run(
            [uv_bin, "build", "--wheel", "--out-dir", str(dist_dir), str(WORKTREE_ROOT)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert build_proc.returncode == 0, f"uv build failed:\n{build_proc.stdout}\n{build_proc.stderr}"
        wheels = sorted(dist_dir.glob("moonbit_corpus-*.whl"))
        assert len(wheels) == 1, f"Expected 1 built wheel, found {wheels}"
        wheel_path = wheels[0]

        # 2. Verify all 6 configs, fresh main.wasm, and packaged vllm_eval_worker are inside the wheel
        with zipfile.ZipFile(wheel_path, "r") as zf:
            names = set(zf.namelist())
        for cfg_name in _resources.BUNDLED_CONFIG_FILENAMES:
            assert f"mbcorpus/_bundled/configs/{cfg_name}" in names, f"Missing bundled config {cfg_name}"
        assert "mbcorpus/_bundled/mbt_core/main.wasm" in names
        assert "mbcorpus/export/vllm_eval_worker.py" in names

        # 3. Create isolated venv and install the built wheel
        venv_proc = subprocess.run(
            [uv_bin, "venv", str(venv_dir), "--python", sys.executable],
            capture_output=True,
            text=True,
            check=False,
        )
        assert venv_proc.returncode == 0, f"uv venv failed:\n{venv_proc.stdout}\n{venv_proc.stderr}"

        venv_py = (
            venv_dir / "Scripts" / "python.exe"
            if sys.platform == "win32"
            else venv_dir / "bin" / "python"
        )
        venv_cli = (
            venv_dir / "Scripts" / "mbcorpus.exe"
            if sys.platform == "win32"
            else venv_dir / "bin" / "mbcorpus"
        )
        assert venv_py.is_file()

        inst_proc = subprocess.run(
            [uv_bin, "pip", "install", "--python", str(venv_py), str(wheel_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert inst_proc.returncode == 0, f"uv pip install failed:\n{inst_proc.stdout}\n{inst_proc.stderr}"

        # 4. Locate installed `site-packages/mbcorpus` and lock it read-only
        loc_proc = subprocess.run(
            [str(venv_py), "-c", "import mbcorpus, pathlib; print(pathlib.Path(mbcorpus.__file__).resolve().parent)"],
            cwd=str(outside_cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        assert loc_proc.returncode == 0, loc_proc.stderr
        installed_pkg_dir = Path(loc_proc.stdout.strip()).resolve()
        assert venv_dir.resolve() in installed_pkg_dir.parents
        assert WORKTREE_ROOT.resolve() not in installed_pkg_dir.parents
        _make_tree_readonly(installed_pkg_dir)

        # 5. Execute `mbcorpus doctor`, `vllm_eval_worker --help`, and full runtime smoke test from outside cwd
        doc_proc = subprocess.run(
            [str(venv_cli), "doctor"],
            cwd=str(outside_cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        assert doc_proc.returncode == 0, f"mbcorpus doctor failed:\n{doc_proc.stdout}\n{doc_proc.stderr}"
        doc_json = json.loads(doc_proc.stdout)
        assert "_bundled" in Path(doc_json["mbt_core_wasm"]).parts

        worker_proc = subprocess.run(
            [str(venv_py), "-m", "mbcorpus.export.vllm_eval_worker", "--help"],
            cwd=str(outside_cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        assert worker_proc.returncode == 0, worker_proc.stderr

        smoke_code = (
            "from pathlib import Path\n"
            "import tempfile\n"
            "from mbcorpus._resources import BUNDLED_CONFIG_FILENAMES, find_source_repo_root, get_config_path\n"
            "from mbcorpus.mbt_bridge import MbtCoreBridge\n"
            "from mbcorpus.rl_verifier.reward_server import RewardVerifierConfig\n"
            "from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool\n"
            "assert find_source_repo_root() is None\n"
            "for name in BUNDLED_CONFIG_FILENAMES:\n"
            "    p = get_config_path(name)\n"
            "    assert p.is_file() and '_bundled' in p.parts, (name, p)\n"
            "bridge = MbtCoreBridge()\n"
            "wasm = bridge.ensure_built()\n"
            "assert wasm.is_file() and '_bundled' in wasm.parts, wasm\n"
            "ana = bridge.analyze_source('smoke.mbt', 'pub fn sq(x : Int) -> Int { x * x }\\n')\n"
            "assert ana.get('has_parse_error') is False\n"
            "cfg = RewardVerifierConfig.from_yaml()\n"
            "assert cfg.wasm_policy_path.is_file() and '_bundled' in cfg.wasm_policy_path.parts\n"
            "assert cfg.pool_dir is not None\n"
            "assert str(cfg.pool_dir).startswith(str((Path(tempfile.gettempdir()) / 'mbcorpus_work_pool').resolve()))\n"
            "with tempfile.TemporaryDirectory() as td:\n"
            "    pool = SnippetSandboxPool(pool_dir=Path(td), bridge=bridge, pool_size=1)\n"
            "    assert '_bundled' in pool.wasm_policy_path.parts\n"
            "    chk = pool.check_impl_only('pub fn sq(x : Int) -> Int { x * x }\\n')\n"
            "    assert chk.passed\n"
            "print('ISOLATED_WHEEL_OK')\n"
        )
        smoke_proc = subprocess.run(
            [str(venv_py), "-c", smoke_code],
            cwd=str(outside_cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        assert smoke_proc.returncode == 0, f"Isolated wheel smoke failed:\n{smoke_proc.stdout}\n{smoke_proc.stderr}"
        assert "ISOLATED_WHEEL_OK" in smoke_proc.stdout
    finally:
        force_rmtree(venv_dir)
        force_rmtree(dist_dir)
