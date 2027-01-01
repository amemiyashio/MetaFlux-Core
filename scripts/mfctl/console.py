"""Interactive control shell, live dashboard, completions, aliases, and CLI installer."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

from mfctl.core import (
    CliError,
    add_common_flags,
    opt,
    repo_root,
    safe_subpath,
)
from mfctl.ui import (
    make_theme,
    progress_bar,
    render_human,
    render_kv_card,
    render_section,
    render_table,
)

QUICK_MENU: tuple[tuple[str, str, list[str]], ...] = (
    ("1", "Doctor (quick hardware & gate check)", ["doctor", "--quick"]),
    ("2", "Status (git, builds, daemons, disk, soak)", ["status"]),
    ("3", "Unified Check (doctor + graph + elf + git)", ["check"]),
    ("4", "Component Graph (wc + vu + provider)", ["graph", "all"]),
    ("5", "CLI Self-Tests (unit + smoke)", ["test", "cli"]),
    ("6", "NVMe Probe", ["nvme", "probe"]),
    ("7", "Audit All (ELF + symbols + contributors)", ["audit", "all"]),
    ("8", "Daemon Status (metafluxd)", ["daemon", "status", "metafluxd"]),
    ("9", "Nix GC Status (fast)", ["nix", "status", "--fast"]),
)


def _cli_path(root: Path | None = None) -> Path:
    base = root if root is not None else repo_root()
    return base / "scripts" / "metaflux"


def _invoke_self_json(
    args_list: Sequence[str],
    *,
    root: Path | None = None,
    timeout: float = 60.0,
) -> tuple[int, dict[str, Any]]:
    base = root if root is not None else repo_root()
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", str(_cli_path(base)), "--json", *args_list],
        cwd=str(base),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        payload = {
            "schema_version": 1,
            "command": args_list[0] if args_list else "metaflux",
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "duration_ms": 0,
            "data": {},
            "errors": [proc.stderr.strip() or proc.stdout.strip() or "invalid JSON output"],
        }
    return proc.returncode, payload


def extract_command_tree(parser: argparse.ArgumentParser) -> dict[str, Any]:
    """Introspect an argparse parser into a nested {options, subcommands} dict."""
    options: list[str] = []
    subcommands: dict[str, Any] = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, subparser in sorted(action.choices.items()):
                subcommands[name] = extract_command_tree(subparser)
        else:
            for flag in action.option_strings:
                if flag not in options:
                    options.append(flag)
    return {"options": sorted(options), "subcommands": subcommands}


def generate_completion(shell_name: str, tree: dict[str, Any]) -> str:
    """Generate a bash, zsh, or fish completion script from extract_command_tree()."""
    root_cmds = sorted(tree.get("subcommands", {}).keys())
    root_opts = sorted(tree.get("options", []))

    if shell_name == "bash":
        cases: list[str] = []
        for cmd, info in sorted(tree.get("subcommands", {}).items()):
            subs = sorted(info.get("subcommands", {}).keys())
            opts = sorted(info.get("options", []))
            words = " ".join(subs + opts)
            cases.append(f'        {cmd}) COMPREPLY=( $(compgen -W "{words}" -- "$cur") ); return 0 ;;')
        case_block = "\n".join(cases)
        return (
            "_metaflux_completions() {\n"
            "    local cur prev cmd\n"
            '    cur="${COMP_WORDS[COMP_CWORD]}"\n'
            '    prev="${COMP_WORDS[COMP_CWORD-1]}"\n'
            '    cmd=""\n'
            "    local i\n"
            "    for ((i=1; i<COMP_CWORD; i++)); do\n"
            '        if [[ "${COMP_WORDS[i]}" != -* ]]; then\n'
            '            cmd="${COMP_WORDS[i]}"\n'
            "            break\n"
            "        fi\n"
            "    done\n"
            '    if [[ -z "$cmd" ]]; then\n'
            f'        COMPREPLY=( $(compgen -W "{" ".join(root_cmds + root_opts)}" -- "$cur") )\n'
            "        return 0\n"
            "    fi\n"
            '    case "$cmd" in\n'
            f"{case_block}\n"
            "    esac\n"
            "}\n"
            "complete -F _metaflux_completions metaflux\n"
        )

    if shell_name == "zsh":
        cmd_entries = [f'"{c}:{c} subcommand"' for c in root_cmds]
        case_lines: list[str] = []
        for cmd, info in sorted(tree.get("subcommands", {}).items()):
            words = sorted(list(info.get("subcommands", {}).keys()) + list(info.get("options", [])))
            joined = " ".join(words)
            case_lines.append(f"        {cmd}) compadd -- {joined} ;;")
        return (
            "#compdef metaflux\n"
            "_metaflux() {\n"
            "    local -a top_cmds\n"
            f"    top_cmds=({' '.join(cmd_entries)})\n"
            "    if (( CURRENT == 2 )); then\n"
            "        _describe 'command' top_cmds\n"
            f"        compadd -- {' '.join(root_opts)}\n"
            "        return\n"
            "    fi\n"
            '    case "${words[2]}" in\n'
            + "\n".join(case_lines)
            + "\n    esac\n"
            "}\n"
            "compdef _metaflux metaflux\n"
        )

    if shell_name == "fish":
        lines = ["# Fish completions for metaflux"]
        for opt_flag in root_opts:
            clean = opt_flag.lstrip("-")
            if opt_flag.startswith("--"):
                lines.append(f"complete -c metaflux -n '__fish_use_subcommand' -l {clean}")
        for cmd, info in sorted(tree.get("subcommands", {}).items()):
            lines.append(f"complete -c metaflux -n '__fish_use_subcommand' -a '{cmd}'")
            sub_words = sorted(info.get("subcommands", {}).keys())
            if sub_words:
                joined = " ".join(sub_words)
                lines.append(f"complete -c metaflux -n '__fish_seen_subcommand_from {cmd}' -a '{joined}'")
            for opt_flag in sorted(info.get("options", [])):
                if opt_flag.startswith("--"):
                    lines.append(f"complete -c metaflux -n '__fish_seen_subcommand_from {cmd}' -l {opt_flag[2:]}")
        return "\n".join(lines) + "\n"

    raise CliError(f"unsupported completion shell: {shell_name}", exit_code=2)


def cmd_completion(args: argparse.Namespace) -> dict[str, Any]:
    shell_name = str(opt(args, "shell_name", "bash"))
    builder: Callable[[], tuple[argparse.ArgumentParser, list[str]]] | None = getattr(
        args, "_parser_factory", None
    )
    if builder is None:
        raise CliError("parser factory unavailable for completion generation", exit_code=1)
    parser, _ = builder()
    tree = extract_command_tree(parser)
    script = generate_completion(shell_name, tree)
    return {
        "shell": shell_name,
        "commands": sorted(tree.get("subcommands", {}).keys()),
        "raw_text": script,
        "summary": f"generated {shell_name} completion for {len(tree.get('subcommands', {}))} commands",
    }


def _plan_install(prefix: Path, name: str, root: Path) -> tuple[Path, Path, bool]:
    if not name or "/" in name or name in {".", ".."}:
        raise CliError(f"invalid CLI binary name: {name!r}", exit_code=2)
    target = _cli_path(root).resolve()
    link_path = prefix.expanduser().resolve(strict=False) / name
    path_entries = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    prefix_resolved = str(prefix.expanduser().resolve(strict=False))
    in_path = any(str(Path(entry).expanduser().resolve(strict=False)) == prefix_resolved for entry in path_entries)
    return link_path, target, in_path


def cmd_install_cli(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    root = repo_root()
    prefix = Path(str(opt(args, "prefix", Path.home() / ".local" / "bin")))
    name = str(opt(args, "name", "metaflux"))
    apply = bool(opt(args, "apply", False))
    uninstall = bool(opt(args, "uninstall", False))
    force = bool(opt(args, "force", False))
    dry_run = bool(opt(args, "dry_run", False))

    link_path, target, in_path = _plan_install(prefix, name, root)

    if uninstall:
        exists = link_path.exists() or link_path.is_symlink()
        if not apply or dry_run:
            return 0, {
                "action": "uninstall",
                "link_path": str(link_path),
                "exists": exists,
                "applied": False,
                "dry_run": True,
                "summary": f"dry-run: would remove {link_path} (exists={exists}; pass --apply)",
            }
        if not exists:
            return 0, {
                "action": "uninstall",
                "link_path": str(link_path),
                "removed": False,
                "summary": f"{link_path} is not installed",
            }
        if not link_path.is_symlink() and not force:
            raise CliError(
                f"refusing to remove non-symlink file {link_path} without --force",
                exit_code=2,
            )
        link_path.unlink()
        return 0, {
            "action": "uninstall",
            "link_path": str(link_path),
            "removed": True,
            "summary": f"removed {link_path}",
        }

    if not target.is_file():
        raise CliError(f"CLI entrypoint not found: {target}", exit_code=3)
    if (link_path.exists() or link_path.is_symlink()) and not force:
        if link_path.is_symlink() and link_path.resolve(strict=False) == target:
            return 0, {
                "action": "install",
                "link_path": str(link_path),
                "target": str(target),
                "in_path": in_path,
                "already_installed": True,
                "applied": False,
                "summary": f"already installed: {link_path} -> {target}",
            }
        if not apply or dry_run:
            return 0, {
                "action": "install",
                "link_path": str(link_path),
                "target": str(target),
                "in_path": in_path,
                "applied": False,
                "dry_run": True,
                "conflict": True,
                "summary": f"dry-run: conflict at {link_path} (pass --force --apply to replace)",
            }
        raise CliError(
            f"destination already exists: {link_path} (pass --force to replace)",
            exit_code=2,
        )

    if not apply or dry_run:
        note = "" if in_path else f" (add {link_path.parent} to PATH)"
        return 0, {
            "action": "install",
            "link_path": str(link_path),
            "target": str(target),
            "in_path": in_path,
            "applied": False,
            "dry_run": True,
            "summary": f"dry-run: would symlink {link_path} -> {target}{note} (pass --apply)",
        }

    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    link_path.symlink_to(target)
    hint = "" if in_path else f"; add {link_path.parent} to PATH"
    return 0, {
        "action": "install",
        "link_path": str(link_path),
        "target": str(target),
        "in_path": in_path,
        "applied": True,
        "summary": f"installed {link_path} -> {target}{hint}",
    }


def _summarize_check_step(name: str, payload: dict[str, Any]) -> str:
    data = payload.get("data", {})
    if not isinstance(data, dict):
        return ""
    if name == "doctor":
        return str(data.get("summary", "")).replace("doctor: ", "")
    if name == "graph":
        checks = data.get("checks", [])
        ok_cnt = sum(1 for c in checks if isinstance(c, dict) and c.get("returncode") == 0)
        return f"{ok_cnt}/{len(checks)} graphs ok"
    if name == "audit-elf":
        elf = data.get("elf", {})
        lc = elf.get("libcuda", {}) if isinstance(elf, dict) else {}
        return f"libcuda={lc.get('dt_needed', lc.get('needed', []))}"
    if name == "git-identity":
        return f"{data.get('local_name', '?')} <{data.get('local_email', '?')}>"
    return str(data.get("summary", ""))


def cmd_check(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    root = repo_root()
    plan = (
        ("doctor", ["doctor", "--quick"]),
        ("graph", ["graph", "all"]),
        ("audit-elf", ["audit", "elf"]),
        ("git-identity", ["git", "check-identity"]),
    )
    steps: list[dict[str, Any]] = []
    overall_ok = True
    for name, cmd_args in plan:
        rc, payload = _invoke_self_json(cmd_args, root=root)
        ok = rc == 0 and bool(payload.get("ok", False))
        overall_ok = overall_ok and ok
        steps.append({
            "name": name,
            "exit_code": rc,
            "ok": ok,
            "duration_ms": int(payload.get("duration_ms", 0) or 0),
            "detail": _summarize_check_step(name, payload),
            "errors": payload.get("errors", []),
        })
    passed = sum(1 for s in steps if s["ok"])
    return (0 if overall_ok else 1), {
        "ok": overall_ok,
        "passed": passed,
        "total": len(steps),
        "steps": steps,
        "summary": f"check: {passed}/{len(steps)} passed",
    }


def _read_hwmon_max_temp_c() -> float | None:
    hwmon_root = Path("/sys/class/hwmon")
    if not hwmon_root.is_dir():
        return None
    best: float | None = None
    for temp_file in hwmon_root.glob("hwmon*/temp1_input"):
        try:
            raw = temp_file.read_text(encoding="utf-8").strip()
            val = float(raw) / 1000.0
            if 0.0 < val < 150.0:
                best = val if best is None else max(best, val)
        except (OSError, ValueError):
            continue
    return round(best, 1) if best is not None else None


def _collect_watch_snapshot(root: Path) -> dict[str, Any]:
    rc, status_payload = _invoke_self_json(["status"], root=root)
    data = status_payload.get("data", {}) if isinstance(status_payload.get("data"), dict) else {}
    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status_rc": rc,
        "status": data,
        "max_temp_c": _read_hwmon_max_temp_c(),
    }


def _render_watch_frame(snapshot: dict[str, Any], *, no_color: bool = False) -> str:
    theme = make_theme(no_color=no_color)
    status_data = snapshot.get("status", {})
    lines = [
        f"{theme.bold(theme.cyan('MetaFlux Live Watch'))}  {theme.dim(snapshot.get('timestamp', ''))}",
        render_human("status", int(snapshot.get("status_rc", 0)), status_data, [], theme=theme).rstrip("\n"),
    ]
    temp = snapshot.get("max_temp_c")
    if isinstance(temp, (int, float)):
        state = "ok" if temp < 75 else ("warn" if temp < 88 else "fail")
        lines.append(render_kv_card("Thermals", [("Max hwmon temp", f"{theme.badge(f'{temp:.1f} C', state)}")], theme))
    disk = status_data.get("disk", {}) if isinstance(status_data, dict) else {}
    if isinstance(disk, dict) and isinstance(disk.get("used_pct"), (int, float)):
        lines.append(f"  Storage meter : {progress_bar(disk['used_pct'] / 100.0, 24, theme)}")
    lines.append(theme.dim("Press Ctrl-C to stop."))
    return "\n".join(lines) + "\n"


def cmd_watch(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    root = repo_root()
    interval = max(0.2, float(opt(args, "interval", 2.0)))
    count = max(0, int(opt(args, "count", 0)))
    as_json = bool(opt(args, "json", False))
    no_color = bool(opt(args, "no_color", False))

    snapshots: list[dict[str, Any]] = []
    iters = 0
    try:
        while True:
            snap = _collect_watch_snapshot(root)
            snapshots.append(snap)
            iters += 1
            if not as_json:
                if sys.stdout.isatty() and iters > 1:
                    sys.stdout.write("\033[2J\033[H")
                elif sys.stdout.isatty() and count != 1:
                    sys.stdout.write("\033[2J\033[H")
                sys.stdout.write(_render_watch_frame(snap, no_color=no_color))
                sys.stdout.flush()
            if count > 0 and iters >= count:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        pass

    latest = snapshots[-1] if snapshots else {}
    return 0, {
        "iterations": iters,
        "interval_sec": interval,
        "latest": latest,
        "summary": "" if not as_json else f"watch captured {iters} snapshot(s)",
    }


def _print_shell_menu(theme: Any) -> str:
    rows = [(key, desc, " ".join(cmd)) for key, desc, cmd in QUICK_MENU]
    rows.append(("0", "Quit", "quit"))
    return "\n".join([
        render_section("MetaFlux Control Menu", theme),
        render_table(("#", "Action", "Command"), rows, theme),
        theme.dim("Tip: type any subcommand directly (e.g. 'doctor', 'bench 215 --dry-run', 'menu', 'help', 'quit')."),
    ])


def _run_shell_command(argv: Sequence[str], root: Path) -> int:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-B", str(_cli_path(root)), *argv],
        cwd=str(root),
        env=env,
    )
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 130


def cmd_shell(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    root = repo_root()
    no_color = bool(opt(args, "no_color", False))
    theme = make_theme(no_color=no_color)
    interactive = sys.stdin.isatty() and sys.stdout.isatty()

    builder: Callable[[], tuple[argparse.ArgumentParser, list[str]]] | None = getattr(
        args, "_parser_factory", None
    )
    history_path: Path | None = None
    rl = None
    if interactive:
        try:
            import readline

            rl = readline
            history_path = safe_subpath(root / ".agent" / "agent_tmp", "cli_history")
            history_path.parent.mkdir(parents=True, exist_ok=True)
            if history_path.is_file():
                readline.read_history_file(str(history_path))
            tree = extract_command_tree(builder()[0]) if builder else {"subcommands": {}}
            cmds = sorted(list(tree.get("subcommands", {}).keys()) + ["menu", "help", "quit", "exit"])

            def completer(text: str, state: int) -> str | None:
                buf = readline.get_line_buffer().lstrip()
                parts = buf.split()
                if len(parts) <= 1 and not buf.endswith(" "):
                    matches = [c for c in cmds if c.startswith(text)]
                else:
                    top = parts[0] if parts else ""
                    sub = tree.get("subcommands", {}).get(top, {})
                    pool = sorted(list(sub.get("subcommands", {}).keys()) + list(sub.get("options", [])))
                    matches = [w for w in pool if w.startswith(text)]
                return matches[state] if state < len(matches) else None

            readline.set_completer(completer)
            readline.parse_and_bind("tab: complete")
        except Exception:
            rl = None

    if interactive or not bool(opt(args, "json", False)):
        sys.stdout.write(theme.bold(theme.cyan("MetaFlux Control Console")) + "\n")
        _run_shell_command(["status", *(["--no-color"] if no_color else [])], root)
        sys.stdout.write(_print_shell_menu(theme) + "\n")
        sys.stdout.flush()

    menu_map = {key: cmd for key, _, cmd in QUICK_MENU}
    commands_run = 0
    try:
        while True:
            try:
                line = input(theme.bold(theme.cyan("metaflux> ")) if interactive else "")
            except EOFError:
                break
            except KeyboardInterrupt:
                sys.stdout.write("\n")
                continue
            raw = line.strip()
            if not raw:
                continue
            if raw in {"0", "q", "quit", "exit"}:
                break
            if raw in {"menu", "?"}:
                sys.stdout.write(_print_shell_menu(theme) + "\n")
                sys.stdout.flush()
                continue
            if raw == "help":
                _run_shell_command(["--help"], root)
                continue
            if raw in menu_map:
                argv = list(menu_map[raw])
            else:
                try:
                    argv = shlex.split(raw)
                except ValueError as exc:
                    sys.stderr.write(f"error: {exc}\n")
                    continue
                if argv[0] in {"shell"}:
                    sys.stderr.write("error: already inside metaflux shell\n")
                    continue
            if no_color and "--no-color" not in argv:
                argv.append("--no-color")
            _run_shell_command(argv, root)
            commands_run += 1
    finally:
        if rl is not None and history_path is not None:
            try:
                rl.set_history_length(200)
                rl.write_history_file(str(history_path))
            except OSError:
                pass

    return 0, {"commands_run": commands_run, "summary": f"shell exited ({commands_run} command(s) run)"}


def _alias_daemon(args: argparse.Namespace, action: str) -> tuple[int, dict[str, Any]]:
    service = str(opt(args, "service", "metafluxd"))
    extra: list[str] = []
    if opt(args, "build", None):
        extra.extend(["--build", str(args.build)])
    if opt(args, "socket", None):
        extra.extend(["--socket", str(args.socket)])
    if opt(args, "dry_run", False):
        extra.append("--dry-run")
    if opt(args, "verbose", False):
        extra.append("--verbose")
    rc, payload = _invoke_self_json(["daemon", action, service, *extra])
    data = payload.get("data", {}) if isinstance(payload.get("data"), dict) else {}
    return rc, data


def _alias_ps(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    rc, payload = _invoke_self_json(["status"])
    data = payload.get("data", {}) if isinstance(payload.get("data"), dict) else {}
    return rc, data


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register console UX subcommands and high-frequency aliases."""
    p_shell = subparsers.add_parser("shell", help="Launch interactive MetaFlux control console.")
    add_common_flags(p_shell)
    p_shell.set_defaults(handler=cmd_shell, command_name="shell")

    p_watch = subparsers.add_parser("watch", help="Live refreshing status and thermal dashboard.")
    add_common_flags(p_watch)
    p_watch.add_argument("--interval", type=float, default=2.0, help="Refresh interval in seconds.")
    p_watch.add_argument("--count", type=int, default=0, help="Stop after N refreshes (0 = infinite).")
    p_watch.set_defaults(handler=cmd_watch, command_name="watch")

    p_comp = subparsers.add_parser("completion", help="Generate shell tab-completion script.")
    add_common_flags(p_comp)
    p_comp.add_argument("shell_name", choices=("bash", "zsh", "fish"), help="Target shell.")
    p_comp.set_defaults(handler=cmd_completion, command_name="completion")

    p_inst = subparsers.add_parser("install-cli", help="Install/remove metaflux symlink on PATH (dry-run default).")
    add_common_flags(p_inst)
    p_inst.add_argument("--prefix", default=str(Path.home() / ".local" / "bin"), help="Install directory.")
    p_inst.add_argument("--name", default="metaflux", help="Executable symlink name.")
    p_inst.add_argument("--apply", action="store_true", help="Actually create/remove the symlink.")
    p_inst.add_argument("--uninstall", action="store_true", help="Remove installed symlink.")
    p_inst.add_argument("--force", action="store_true", help="Replace existing destination.")
    p_inst.set_defaults(handler=cmd_install_cli, command_name="install-cli")

    p_check = subparsers.add_parser("check", help="Fast unified health check (doctor + graph + elf + git).")
    add_common_flags(p_check)
    p_check.set_defaults(handler=cmd_check, command_name="check")

    p_up = subparsers.add_parser("up", help="Shortcut for `daemon start`.")
    add_common_flags(p_up)
    p_up.add_argument("service", nargs="?", choices=("metafluxd", "kvd"), default="metafluxd")
    p_up.add_argument("--build", choices=("wc", "vu", "dev"), default=None)
    p_up.add_argument("--socket", default=None)
    p_up.set_defaults(handler=lambda a: _alias_daemon(a, "start"), command_name="up")

    p_down = subparsers.add_parser("down", help="Shortcut for `daemon stop`.")
    add_common_flags(p_down)
    p_down.add_argument("service", nargs="?", choices=("metafluxd", "kvd"), default="metafluxd")
    p_down.add_argument("--socket", default=None)
    p_down.set_defaults(handler=lambda a: _alias_daemon(a, "stop"), command_name="down")

    p_ps = subparsers.add_parser("ps", help="Shortcut for `status`.")
    add_common_flags(p_ps)
    p_ps.set_defaults(handler=_alias_ps, command_name="ps")
