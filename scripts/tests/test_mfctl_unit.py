"""Offline unit tests for MetaFlux-Core unified control plane (scripts/mfctl)."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib
import importlib.util
from importlib.machinery import SourceFileLoader
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mfctl import SCHEMA_VERSION, __version__
from mfctl import build as mf_build
from mfctl import core as mf_core
from mfctl import doctor as mf_doctor
from mfctl import verify as mf_verify


def _load_metaflux_module():
    loader = SourceFileLoader("metaflux_cli_entry", str(SCRIPTS_DIR / "metaflux"))
    spec = importlib.util.spec_from_loader("metaflux_cli_entry", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _make_fake_repo(tmp: Path) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.25)\n", encoding="utf-8")
    (tmp / ".agent" / "agent_tmp" / "harness").mkdir(parents=True)
    (tmp / "tmp" / "build").mkdir(parents=True)
    return tmp


class TestCore(unittest.TestCase):
    def test_constants_and_version(self) -> None:
        self.assertEqual(SCHEMA_VERSION, 1)
        self.assertEqual(mf_core.SCHEMA_VERSION, 1)
        self.assertEqual(__version__, "0.1.0")
        self.assertIn("wc", mf_core.BUILD_PROFILES)
        self.assertIn("vu", mf_core.BUILD_PROFILES)
        self.assertIn("provider", mf_core.BUILD_PROFILES)
        self.assertIn("vulkan-worker-check", mf_core.PROTECTED_BUILDS)
        self.assertIn("vulkan-uni", mf_core.PROTECTED_BUILDS)

    def test_repo_root(self) -> None:
        self.assertEqual(mf_core.repo_root(), REPO_ROOT)

    def test_build_dir_profiles_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_fake_repo(Path(td))
            self.assertEqual(
                mf_core.build_dir("wc", root=root),
                (root / "tmp/build/vulkan-worker-check").resolve(),
            )
            self.assertEqual(
                mf_core.build_dir("scratch-exp", root=root),
                (root / "tmp/build/scratch-exp").resolve(),
            )
            for bad in ("", "../outside", "a/b", "a\\b", ".", ".."):
                with self.assertRaises(mf_core.CliError) as ctx:
                    mf_core.build_dir(bad, root=root)
                self.assertEqual(ctx.exception.exit_code, 2)

    def test_safe_subpath(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "root"
            outside = base / "outside"
            root.mkdir()
            outside.mkdir()
            child = root / "sub"
            child.mkdir()
            self.assertEqual(mf_core.safe_subpath(root, "sub"), child.resolve())
            self.assertEqual(mf_core.safe_subpath(root, root, allow_root=True), root.resolve())
            with self.assertRaises(mf_core.CliError) as ctx:
                mf_core.safe_subpath(root, root)
            self.assertEqual(ctx.exception.exit_code, 2)
            with self.assertRaises(mf_core.CliError) as ctx:
                mf_core.safe_subpath(root, "../outside")
            self.assertEqual(ctx.exception.exit_code, 2)
            with self.assertRaises(mf_core.CliError) as ctx:
                mf_core.safe_subpath(root, str(outside))
            self.assertEqual(ctx.exception.exit_code, 2)
            with self.assertRaises(mf_core.CliError) as ctx:
                mf_core.safe_subpath(root, "bad\x00name")
            self.assertEqual(ctx.exception.exit_code, 2)

            link = root / "escape-link"
            os.symlink(outside, link)
            with self.assertRaises(mf_core.CliError) as ctx:
                mf_core.safe_subpath(root, "escape-link")
            self.assertEqual(ctx.exception.exit_code, 2)

            dangling = root / "dangling-link"
            os.symlink(base / "nonexistent-target", dangling)
            with self.assertRaises(mf_core.CliError) as ctx:
                mf_core.safe_subpath(root, "dangling-link")
            self.assertEqual(ctx.exception.exit_code, 2)

    def test_nix_wrap_and_env_wrap(self) -> None:
        default_cmd = mf_core.nix_wrap(["cmake", "--version"])
        self.assertEqual(default_cmd[:4], ["nix", "develop", ".", "--ignore-environment"])
        self.assertIn("--keep", default_cmd)
        self.assertEqual(default_cmd[-3:], ["--command", "cmake", "--version"])

        named_cmd = mf_core.nix_wrap(["ctest"], shell="vulkan-runtime", keep_env=("HOME",))
        self.assertEqual(
            named_cmd,
            ["nix", "develop", ".#vulkan-runtime", "--ignore-environment", "--keep", "HOME", "--command", "ctest"],
        )
        wrapped = mf_core.env_wrap(["ctest"], {"FOO": "1"})
        self.assertEqual(wrapped, ["env", "FOO=1", "ctest"])

    def test_run_cmd_dry_run_capture_errors(self) -> None:
        dry = mf_core.run_cmd(["definitely-not-a-real-binary-xyz"], dry_run=True)
        self.assertTrue(dry.dry_run)
        self.assertEqual(dry.returncode, 0)

        ok = mf_core.run_cmd([sys.executable, "-c", "print('hello')"], capture=True, check=True)
        self.assertEqual(ok.stdout.strip(), "hello")
        self.assertFalse(ok.dry_run)

        with self.assertRaises(mf_core.CliError) as ctx:
            mf_core.run_cmd([sys.executable, "-c", "import sys; sys.exit(7)"], capture=True, check=True)
        self.assertEqual(ctx.exception.exit_code, 1)

        with self.assertRaises(mf_core.CliError) as ctx:
            mf_core.run_cmd(["definitely-not-a-real-binary-xyz"])
        self.assertEqual(ctx.exception.exit_code, 3)

    def test_gpu_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "sub" / ".gpu.lock"
            with mf_core.gpu_lock(lock_path) as got:
                self.assertEqual(got, lock_path)
                self.assertTrue(lock_path.exists())

    def test_common_flags_and_envelope(self) -> None:
        root = argparse.ArgumentParser()
        mf_core.add_common_flags(root)
        subs = root.add_subparsers(dest="cmd")
        sub = subs.add_parser("ping")
        mf_core.add_common_flags(sub)

        a1 = root.parse_args(["--json", "ping"])
        a2 = root.parse_args(["ping", "--json"])
        self.assertTrue(mf_core.opt(a1, "json", False))
        self.assertTrue(mf_core.opt(a2, "json", False))
        self.assertFalse(mf_core.opt(a2, "dry_run", False))

        env = mf_core.make_envelope("ping", True, 0, 12, {"x": 1}, [])
        self.assertEqual(env["schema_version"], 1)
        self.assertEqual(env["command"], "ping")
        self.assertTrue(env["ok"])
        self.assertEqual(env["exit_code"], 0)
        self.assertEqual(env["duration_ms"], 12)
        self.assertEqual(env["data"], {"x": 1})
        self.assertEqual(env["errors"], [])


class TestCliEntrypoint(unittest.TestCase):
    def test_json_flag_before_and_after_subcommand(self) -> None:
        cli = _load_metaflux_module()
        for argv in (["--json", "env", "--shell", "default"], ["env", "--shell", "default", "--json"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(argv)
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["command"], "env")
            self.assertTrue(payload["ok"])
            self.assertIn("nix develop .", payload["data"]["command"])

    def test_missing_subcommand_and_version(self) -> None:
        cli = _load_metaflux_module()
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["--json"])
        self.assertEqual(rc, 2)
        payload = json.loads(buf.getvalue())
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["exit_code"], 2)

        vbuf = io.StringIO()
        with redirect_stdout(vbuf):
            rc_v = cli.main(["--version"])
        self.assertEqual(rc_v, 0)
        self.assertIn("0.1.0", vbuf.getvalue())

    def test_normalize_result_variants(self) -> None:
        cli = _load_metaflux_module()
        self.assertEqual(cli._normalize_result({"a": 1}), (0, {"a": 1}))
        self.assertEqual(cli._normalize_result((3, {"b": 2})), (3, {"b": 2}))
        self.assertEqual(cli._normalize_result(5), (5, {}))

    def test_cli_error_and_interrupt_handling(self) -> None:
        cli = _load_metaflux_module()
        with mock.patch.object(
            mf_build,
            "cmd_clean",
            side_effect=mf_core.CliError("blocked", exit_code=2, details={"why": "protected"}),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["--json", "clean", "vulkan-uni"])
            self.assertEqual(rc, 2)
            payload = json.loads(buf.getvalue())
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["errors"], ["blocked"])
            self.assertEqual(payload["data"], {"why": "protected"})

        with mock.patch.object(mf_doctor, "cmd_env", side_effect=KeyboardInterrupt):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["env", "--json"])
            self.assertEqual(rc, 130)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["exit_code"], 130)
            self.assertEqual(payload["errors"], ["interrupted"])


class TestDoctor(unittest.TestCase):
    def test_admission_quick_approved_and_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_fake_repo(Path(td))
            adm_file = root / ".agent/agent_tmp/harness/repo-admission.json"
            adm_file.write_text(
                json.dumps({
                    "repo_review": {
                        "repo_decision": "approve",
                        "repo_reviewer": "tester",
                        "repo_reviewed_at": "2027-01-01T00:00:00Z",
                        "repo_harness_digest": "abc123",
                    }
                }),
                encoding="utf-8",
            )
            info, errs = mf_doctor._probe_admission(root, quick=True, dry_run=False, verbose=False)
            self.assertEqual(info["status"], "approved")
            self.assertEqual(errs, [])

            adm_file.write_text(
                json.dumps({"repo_review": {"repo_decision": "reject"}}),
                encoding="utf-8",
            )
            info2, errs2 = mf_doctor._probe_admission(root, quick=True, dry_run=False, verbose=False)
            self.assertEqual(info2["status"], "reject")
            self.assertTrue(errs2)

    def test_scan_daemons_and_latest_soak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            proc = base / "proc"
            (proc / "101").mkdir(parents=True)
            (proc / "101" / "cmdline").write_bytes(b"/tmp/metafluxd\x00--listen\x00foo\x00")
            (proc / "202").mkdir(parents=True)
            (proc / "202" / "cmdline").write_bytes(b"/usr/bin/python3\x00script.py\x00")
            (proc / "303").mkdir(parents=True)
            (proc / "303" / "cmdline").write_bytes(b"/tmp/metaflux-kvd\x00--port\x001\x00")
            daemons = mf_doctor._scan_daemons(proc)
            self.assertEqual([d["name"] for d in daemons], ["metafluxd", "metaflux-kvd"])

            root = _make_fake_repo(base / "repo")
            soak_dir = root / ".agent/agent_tmp/soak"
            soak_dir.mkdir(parents=True)
            older = soak_dir / "old.json"
            newer = soak_dir / "new.json"
            older.write_text(json.dumps({"ok": True, "iterations": 1}), encoding="utf-8")
            newer.write_text(json.dumps({"ok": True, "iterations": 10, "alerts": []}), encoding="utf-8")
            os.utime(older, (1000, 1000))
            os.utime(newer, (2000, 2000))
            latest = mf_doctor._latest_soak_report(root)
            assert latest is not None
            self.assertEqual(Path(latest["path"]), newer)
            self.assertEqual(latest["iterations"], 10)

    def test_doctor_quick_cmd_with_temp_repo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_fake_repo(Path(td))
            (root / ".agent/agent_tmp/harness/repo-admission.json").write_text(
                json.dumps({"repo_review": {"repo_decision": "approve", "repo_reviewer": "amamiya"}}),
                encoding="utf-8",
            )
            args = argparse.Namespace(quick=True, build_profile="wc", dry_run=False, verbose=False)
            with mock.patch.object(mf_doctor, "repo_root", return_value=root):
                rc, data = mf_doctor.cmd_doctor(args)
            self.assertEqual(rc, 0)
            self.assertEqual(data["admission"]["status"], "approved")


class TestBuild(unittest.TestCase):
    def test_build_dry_run_and_presets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_fake_repo(Path(td))
            (root / "CMakePresets.json").write_text(
                json.dumps({
                    "configurePresets": [
                        {"name": "hidden-base", "hidden": True},
                        {"name": "custom-preset"},
                    ],
                    "buildPresets": [{"name": "custom-preset"}],
                }),
                encoding="utf-8",
            )
            self.assertEqual(mf_build.load_presets(root), {"custom-preset"})

            with mock.patch.object(mf_build, "repo_root", return_value=root):
                rc, data = mf_build.cmd_build(
                    argparse.Namespace(profile="all", jobs=4, target=None, configure=False, nix=False, dry_run=True, verbose=False)
                )
                self.assertEqual(rc, 0)
                self.assertEqual(data["profiles"], ["wc", "vu", "provider"])
                self.assertEqual(len(data["steps"]), 3)
                self.assertIn("--parallel", data["steps"][0]["argv"])

                rc2, data2 = mf_build.cmd_build(
                    argparse.Namespace(profile="custom-preset", jobs=2, target="foo", configure=True, nix=True, dry_run=True, verbose=False)
                )
                self.assertEqual(rc2, 0)
                self.assertEqual(len(data2["steps"]), 2)
                self.assertEqual(data2["steps"][0]["argv"][:2], ["nix", "develop"])
                self.assertIn("foo", data2["steps"][1]["argv"])

                with self.assertRaises(mf_core.CliError) as ctx:
                    mf_build.cmd_build(
                        argparse.Namespace(profile="no-such-preset", jobs=2, target=None, configure=False, nix=False, dry_run=True, verbose=False)
                    )
                self.assertEqual(ctx.exception.exit_code, 2)

    def test_clean_protection_and_apply(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_fake_repo(Path(td))
            broot = root / "tmp/build"
            with mock.patch.object(mf_build, "repo_root", return_value=root):
                for prot in mf_core.PROTECTED_BUILDS:
                    (broot / prot).mkdir(parents=True, exist_ok=True)
                    with self.assertRaises(mf_core.CliError) as ctx:
                        mf_build.cmd_clean(argparse.Namespace(target=prot, apply=True, dry_run=False))
                    self.assertEqual(ctx.exception.exit_code, 2)
                    self.assertTrue((broot / prot).is_dir())

                for bad in ("../escape", "a/b", ".", "..", "foo..bar", ".hidden"):
                    with self.assertRaises(mf_core.CliError) as ctx:
                        mf_build.cmd_clean(argparse.Namespace(target=bad, apply=True, dry_run=False))
                    self.assertEqual(ctx.exception.exit_code, 2)

                ext = Path(td) / "external-dir"
                ext.mkdir()
                os.symlink(ext, broot / "symlink-dir")
                with self.assertRaises(mf_core.CliError) as ctx:
                    mf_build.cmd_clean(argparse.Namespace(target="symlink-dir", apply=True, dry_run=False))
                self.assertEqual(ctx.exception.exit_code, 2)

                with self.assertRaises(mf_core.CliError) as ctx:
                    mf_build.cmd_clean(argparse.Namespace(target="does-not-exist", apply=False, dry_run=False))
                self.assertEqual(ctx.exception.exit_code, 3)

                scratch = broot / "scratch-clean-me"
                scratch.mkdir()
                (scratch / "file.txt").write_text("temp", encoding="utf-8")

                rc_dry, d_dry = mf_build.cmd_clean(argparse.Namespace(target="scratch-clean-me", apply=False, dry_run=False))
                self.assertEqual(rc_dry, 0)
                self.assertTrue(d_dry["dry_run"])
                self.assertTrue(scratch.is_dir())

                rc_app, d_app = mf_build.cmd_clean(argparse.Namespace(target="scratch-clean-me", apply=True, dry_run=False))
                self.assertEqual(rc_app, 0)
                self.assertTrue(d_app["applied"])
                self.assertFalse(scratch.exists())


class TestVerify(unittest.TestCase):
    def test_parsers(self) -> None:
        # Both English and localized readelf -d outputs
        en_readelf = " 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]\n"
        zh_readelf = " 0x0000000000000001 (NEEDED)             共享库：[libc.so.6]\n"
        multi = (
            " 0x01 (NEEDED) Shared library: [libc.so.6]\n"
            " 0x01 (NEEDED) Shared library: [libdl.so.2]\n"
        )
        self.assertEqual(mf_verify.parse_dt_needed(en_readelf), ["libc.so.6"])
        self.assertEqual(mf_verify.parse_dt_needed(zh_readelf), ["libc.so.6"])
        self.assertEqual(mf_verify.parse_dt_needed(multi), ["libc.so.6", "libdl.so.2"])

        self.assertEqual(mf_verify.find_forbidden_undefined_symbols(" U memcpy@GLIBC_2.14\n"), [])
        self.assertEqual(
            mf_verify.find_forbidden_undefined_symbols(" U vkCreateInstance@VULKAN_1\n U hsa_init\n U hsa_init\n"),
            ["hsa_init", "vkCreateInstance"],
        )

        sym_txt = (
            "MF_CUDA_INTERNAL(mf_cuda_provider_bootstrap_abi_version)\n"
            "MF_CUDA_SYMBOL(cuInit, 1000, IMPLEMENTED, INIT, (unsigned int flags), (flags))\n"
            "MF_CUDA_SYMBOL(cuFoo, 1000, TYPED_STUB, REGULAR, (void), ())\n"
            "MF_CUDA_SYMBOL(cuBar, 1000, IMPLEMENTED, REGULAR, (void), ())\n"
        )
        parsed = mf_verify.parse_symbols_def(sym_txt, "MF_CUDA_SYMBOL")
        self.assertEqual(parsed["total"], 3)
        self.assertEqual(parsed["implemented"], 2)
        self.assertEqual(parsed["typed_stub"], 1)
        self.assertEqual(parsed["other"], 0)

        sync_txt = (
            "OK\n"
            "Validation Error: [ VUID-vkCmdDispatch-None-08600 ] hazard\n"
            "Validation Error: [ SYNC-HAZARD-WRITE-AFTER-WRITE ] details\n"
            "Repeat: SYNC-HAZARD-WRITE-AFTER-WRITE and SYNC-HAZARD-READ-AFTER-WRITE\n"
        )
        sv = mf_verify.parse_syncval_output(sync_txt)
        self.assertEqual(sv["vuid_count"], 1)
        self.assertEqual(sv["unique_vuids"], ["VUID-vkCmdDispatch-None-08600"])
        self.assertEqual(sv["sync_hazard_count"], 3)
        self.assertEqual(
            sv["sync_hazard_counts"],
            {"SYNC-HAZARD-READ-AFTER-WRITE": 1, "SYNC-HAZARD-WRITE-AFTER-WRITE": 2},
        )

        raw_log = (
            "aaaaaaaaaaaaaaaa\x00Alice\x00a@x\x00Alice\x00a@x\x00feat: x\n\nCo-authored-by: Bob <b@x>\x1e"
            "bbbbbbbbbbbbbbbb\x00Alice\x00a@x\x00Carol\x00c@x\x00fix: y\n\nSigned-off-by: Carol <c@x>\nGenerated-by: Tool\x1e"
        )
        audit = mf_verify.parse_git_log_audit(raw_log)
        self.assertEqual(audit["commit_count"], 2)
        self.assertEqual(audit["unique_authors"], ["Alice <a@x>"])
        self.assertEqual(audit["unique_committers"], ["Alice <a@x>", "Carol <c@x>"])
        self.assertEqual(audit["trailer_count"], 3)

    def test_real_symbols_def_read_only(self) -> None:
        _, sym_data = mf_verify._audit_symbols(REPO_ROOT)
        self.assertTrue(sym_data["ok"])
        self.assertEqual(sym_data["tables"]["cuda_driver"]["total"], 200)
        self.assertEqual(sym_data["tables"]["nvml"]["total"], 131)

    def test_dry_run_commands(self) -> None:
        rc, d = mf_verify.cmd_test(
            argparse.Namespace(suite="vu", filter=None, nix=False, dry_run=True, verbose=False, json=True)
        )
        self.assertEqual(rc, 0)
        argv = d["results"][0]["argv"]
        self.assertIn(".#vulkan-runtime", argv)
        self.assertIn("METAFLUX_REQUIRE_LIVE_VULKAN_GPU=1", argv)

        rc_pt, d_pt = mf_verify.cmd_test(
            argparse.Namespace(suite="pytorch", filter=None, nix=False, dry_run=True, verbose=False, json=True)
        )
        self.assertEqual(rc_pt, 0)
        pt_argv = d_pt["results"][0]["argv"]
        self.assertIn(".#vulkan-runtime", pt_argv)
        self.assertIn(".#pytorch-baseline", pt_argv)

        with self.assertRaises(mf_core.CliError) as ctx:
            mf_verify.cmd_test(
                argparse.Namespace(suite="pytorch-one", filter=None, nix=False, dry_run=True, verbose=False, json=True)
            )
        self.assertEqual(ctx.exception.exit_code, 2)

        rc_g, d_g = mf_verify.cmd_graph(
            argparse.Namespace(profile="all", layout=True, dry_run=True, verbose=False, json=True)
        )
        self.assertEqual(rc_g, 0)
        self.assertEqual(len(d_g["checks"]), 6)

        rc_s, d_s = mf_verify.cmd_syncval(
            argparse.Namespace(mode="core", filter=None, dry_run=True, verbose=False, json=True)
        )
        self.assertEqual(rc_s, 0)
        sv_argv = d_s["argv"]
        for key, val in mf_verify.SYNCVAL_ENV.items():
            self.assertIn(f"{key}={val}", sv_argv)


class TestOptionalS2Modules(unittest.TestCase):
    def test_bench_soak_helpers_if_present(self) -> None:
        try:
            bench = importlib.import_module("mfctl.bench")
        except ModuleNotFoundError:
            self.skipTest("mfctl.bench not yet installed")
        pct = getattr(bench, "percentile", None)
        if callable(pct):
            samples = [float(i) for i in range(1, 101)]
            self.assertAlmostEqual(pct(samples, 50), 50.5, delta=1.5)
            self.assertAlmostEqual(pct(samples, 95), 95.5, delta=1.5)
            self.assertAlmostEqual(pct(samples, 99), 99.5, delta=1.5)

    def test_ops_identity_and_commit_guards_if_present(self) -> None:
        try:
            ops = importlib.import_module("mfctl.ops")
        except ModuleNotFoundError:
            self.skipTest("mfctl.ops not yet installed")
        cli = _load_metaflux_module()
        self.assertTrue(hasattr(ops, "register"))
        for bad_msg in ("", "wip update"):
            buf_out = io.StringIO()
            buf_err = io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = cli.main(["--json", "--dry-run", "commit", "-m", bad_msg])
            if rc == 2:
                payload = json.loads(buf_out.getvalue())
                self.assertFalse(payload["ok"])


class TestUiAndConsole(unittest.TestCase):
    def test_color_theme_no_color_and_table_and_config(self) -> None:
        mf_ui = importlib.import_module("mfctl.ui")
        self.assertFalse(mf_ui.detect_color(no_color=True))
        theme = mf_ui.ColorTheme(enabled=False)
        self.assertEqual(theme.badge("OK", "ok"), "[OK]")
        tbl = mf_ui.render_table(("Name", "Val"), [("alpha", "1"), ("b", "22")], theme)
        self.assertIn("alpha", tbl)
        self.assertIn("22", tbl)
        bar = mf_ui.progress_bar(0.5, width=10, theme=theme)
        self.assertIn("#####.....", bar)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".metaflux.toml").write_text('[defaults]\njobs = 4\n', encoding="utf-8")
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(root / "xdg")}):
                cfg = mf_ui.load_cli_config(root)
            self.assertEqual(cfg["defaults"]["jobs"], 4)

    def test_completion_generation_bash_zsh_fish(self) -> None:
        cli = _load_metaflux_module()
        mf_console = importlib.import_module("mfctl.console")
        parser, _ = cli.build_parser()
        tree = mf_console.extract_command_tree(parser)
        for cmd in ("doctor", "build", "test", "soak", "shell", "watch", "completion", "install-cli", "check", "up", "down", "ps"):
            self.assertIn(cmd, tree["subcommands"])
        self.assertIn("_metaflux_completions", mf_console.generate_completion("bash", tree))
        self.assertIn("#compdef metaflux", mf_console.generate_completion("zsh", tree))
        self.assertIn("complete -c metaflux", mf_console.generate_completion("fish", tree))

    def test_install_cli_dry_run_apply_conflict_and_uninstall(self) -> None:
        mf_console = importlib.import_module("mfctl.console")
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "bin"
            # Dry-run creates nothing.
            rc, d = mf_console.cmd_install_cli(
                argparse.Namespace(prefix=str(prefix), name="metaflux", apply=False, uninstall=False, force=False, dry_run=True)
            )
            self.assertEqual(rc, 0)
            self.assertFalse((prefix / "metaflux").exists())
            self.assertTrue(d["dry_run"])

            # Apply creates symlink.
            rc, d = mf_console.cmd_install_cli(
                argparse.Namespace(prefix=str(prefix), name="metaflux", apply=True, uninstall=False, force=False, dry_run=False)
            )
            self.assertEqual(rc, 0)
            self.assertTrue((prefix / "metaflux").is_symlink())

            # Uninstall removes symlink.
            rc, d = mf_console.cmd_install_cli(
                argparse.Namespace(prefix=str(prefix), name="metaflux", apply=True, uninstall=True, force=False, dry_run=False)
            )
            self.assertEqual(rc, 0)
            self.assertTrue(d["removed"])
            self.assertFalse((prefix / "metaflux").exists())

            # Refuse overwriting unrelated regular file without --force.
            prefix.mkdir(parents=True, exist_ok=True)
            (prefix / "metaflux").write_text("#!/bin/sh\n", encoding="utf-8")
            with self.assertRaises(mf_core.CliError) as ctx:
                mf_console.cmd_install_cli(
                    argparse.Namespace(prefix=str(prefix), name="metaflux", apply=True, uninstall=False, force=False, dry_run=False)
                )
            self.assertEqual(ctx.exception.exit_code, 2)


if __name__ == "__main__":
    unittest.main()
