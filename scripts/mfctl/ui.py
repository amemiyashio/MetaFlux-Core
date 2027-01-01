"""Terminal presentation helpers: ANSI colors, cards, tables, and CLI config."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tomllib
from typing import Any, Sequence

from mfctl.core import CliError, repo_root


class ColorTheme:
    """Minimal ANSI color helper that degrades cleanly on non-TTY / NO_COLOR."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def badge(self, label: str, state: str) -> str:
        tag = f"[{label}]"
        if state in {"ok", "pass", "passed", "approved", "clean", "running", "active"}:
            return self.green(tag)
        if state in {"warn", "warning", "dry-run", "dirty", "skipped", "idle", "none"}:
            return self.yellow(tag)
        if state in {"fail", "failed", "error", "err", "missing", "denied", "blocked"}:
            return self.red(tag)
        return self.cyan(tag)


def detect_color(*, no_color: bool = False, stream: Any = None) -> bool:
    """Return True when ANSI colors should be emitted to stream."""
    if no_color:
        return False
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "") == "dumb":
        return False
    target = sys.stdout if stream is None else stream
    isatty = getattr(target, "isatty", None)
    return bool(callable(isatty) and isatty())


def make_theme(*, no_color: bool = False, stream: Any = None) -> ColorTheme:
    return ColorTheme(detect_color(no_color=no_color, stream=stream))


def terminal_width(default: int = 88) -> int:
    try:
        cols = shutil.get_terminal_size((default, 24)).columns
        return max(48, min(cols, 140))
    except OSError:
        return default


def render_section(title: str, theme: ColorTheme) -> str:
    width = min(terminal_width(), 72)
    bar = "-" * max(4, width - len(title) - 3)
    return f"{theme.bold(theme.cyan(title))} {theme.dim(bar)}"


def render_kv_card(
    title: str,
    rows: Sequence[tuple[str, str]],
    theme: ColorTheme,
) -> str:
    if not rows:
        return render_section(title, theme)
    key_w = max(len(k) for k, _ in rows)
    lines = [render_section(title, theme)]
    for key, val in rows:
        lines.append(f"  {theme.dim(key.ljust(key_w))} : {val}")
    return "\n".join(lines)


def render_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    theme: ColorTheme,
) -> str:
    if not headers:
        return ""
    widths = [len(str(h)) for h in headers]
    str_rows = [[str(c) for c in row] for row in rows]
    for row in str_rows:
        for idx, cell in enumerate(row):
            if idx < len(widths):
                widths[idx] = max(widths[idx], len(cell))
    header_line = "  ".join(theme.bold(str(h).ljust(widths[i])) for i, h in enumerate(headers))
    sep_line = theme.dim("  ".join("-" * w for w in widths))
    body = [
        "  ".join(cell.ljust(widths[i]) if i < len(widths) else cell for i, cell in enumerate(row))
        for row in str_rows
    ]
    return "\n".join([header_line, sep_line, *body])


def progress_bar(ratio: float, width: int = 20, theme: ColorTheme | None = None) -> str:
    clamped = max(0.0, min(1.0, float(ratio)))
    filled = int(round(clamped * width))
    empty = max(0, width - filled)
    bar = "#" * filled + "." * empty
    pct = f"{clamped * 100:5.1f}%"
    if theme is not None:
        if clamped >= 0.90:
            bar = theme.red(bar)
        elif clamped >= 0.75:
            bar = theme.yellow(bar)
        else:
            bar = theme.green(bar)
    return f"[{bar}] {pct}"


def _format_doctor(data: dict[str, Any], theme: ColorTheme) -> str:
    rows: list[tuple[str, str]] = []
    profile = data.get("build_profile", data.get("profile", "wc"))
    rows.append(("Profile", str(profile)))
    devices = data.get("devices") if isinstance(data.get("devices"), dict) else data
    kfd = devices.get("kfd")
    if isinstance(kfd, dict):
        exists = bool(kfd.get("exists", kfd.get("present")))
        rw = bool(kfd.get("rw", kfd.get("accessible")))
        state = "ok" if rw else ("missing" if not exists else "denied")
        rows.append(("KFD (/dev/kfd)", theme.badge(state.upper(), state)))
    render = devices.get("render_nodes")
    if isinstance(render, list):
        accessible = sum(1 for item in render if isinstance(item, dict) and (item.get("rw") or item.get("accessible")))
        state = "ok" if accessible else "missing"
        nodes = ", ".join(str(item.get("path", "")) for item in render if isinstance(item, dict)) or "none"
        rows.append(("DRI Render Nodes", f"{theme.badge(f'{accessible}/{len(render)}', state)} {nodes}"))
    nvme = devices.get("nvme_devices")
    if isinstance(nvme, list):
        state = "ok" if nvme else "warn"
        rows.append(("NVMe Devices", f"{theme.badge(str(len(nvme)), state)} {', '.join(map(str, nvme)) or 'none'}"))
    disk = data.get("disk")
    if isinstance(disk, dict):
        free_gib = disk.get("free_gib")
        used_pct = disk.get("used_pct")
        if isinstance(free_gib, (int, float)) and isinstance(used_pct, (int, float)):
            rows.append(("Disk Space", f"{progress_bar(used_pct / 100.0, 18, theme)}  {free_gib:.1f} GiB free"))
    elf = data.get("elf_hygiene") if isinstance(data.get("elf_hygiene"), dict) else data.get("elf")
    if isinstance(elf, dict):
        libcuda = elf.get("libcuda", {})
        if isinstance(libcuda, dict) and (libcuda.get("present") or libcuda.get("exists")):
            ok = libcuda.get("status") == "ok" or bool(libcuda.get("ok"))
            needed = libcuda.get("dt_needed", libcuda.get("needed", []))
            rows.append(("libcuda DT_NEEDED", f"{theme.badge('OK' if ok else 'FAIL', 'ok' if ok else 'fail')} {needed}"))
        mfd = elf.get("metafluxd", {})
        if isinstance(mfd, dict) and (mfd.get("present") or mfd.get("exists")):
            ok = mfd.get("status") == "ok" or bool(mfd.get("ok"))
            rows.append(("metafluxd Static GPU", f"{theme.badge('CLEAN' if ok else 'FAIL', 'ok' if ok else 'fail')} forbidden={mfd.get('forbidden_undefined_symbols', [])}"))
    git_info = data.get("git")
    if isinstance(git_info, dict):
        dirty = int(git_info.get("dirty_count", 0) or 0)
        ident = f"{git_info.get('user_name', '?')} <{git_info.get('user_email', '?')}>"
        state = "clean" if dirty == 0 else "dirty"
        rows.append(("Git", f"{theme.badge(state.upper(), state)} dirty={dirty} | {ident}"))
    adm = data.get("admission")
    if isinstance(adm, dict):
        st = str(adm.get("status", "unknown"))
        rows.append(("Harness Gate", f"{theme.badge(st.upper(), st)} reviewer={adm.get('reviewer', '-')}"))
    if len(rows) <= 1 and isinstance(data.get("summary"), str):
        return f"{theme.badge('DOCTOR', 'ok')} {data['summary']}"
    return render_kv_card("MetaFlux Doctor", rows, theme)


def _format_status(data: dict[str, Any], theme: ColorTheme) -> str:
    rows: list[tuple[str, str]] = []
    git_info = data.get("git")
    if isinstance(git_info, dict):
        branch = git_info.get("branch", "?")
        head = str(git_info.get("head", ""))[:8]
        dirty = int(git_info.get("dirty_count", 0) or 0)
        state = "clean" if dirty == 0 else "dirty"
        rows.append(("Git", f"{branch} @ {head}  {theme.badge(f'dirty={dirty}', state)}"))
    builds = data.get("builds")
    if isinstance(builds, dict):
        parts = []
        for name, info in builds.items():
            exists = bool(info.get("exists")) if isinstance(info, dict) else bool(info)
            parts.append(f"{name}:{theme.green('yes') if exists else theme.dim('no')}")
        rows.append(("Builds", "  ".join(parts)))
    daemons = data.get("daemons")
    if isinstance(daemons, list):
        if daemons:
            desc = ", ".join(f"{d.get('name')}({d.get('pid')})" for d in daemons if isinstance(d, dict))
            rows.append(("Daemons", f"{theme.badge('RUNNING', 'running')} {desc}"))
        else:
            rows.append(("Daemons", f"{theme.badge('IDLE', 'idle')} 0 active"))
    disk = data.get("disk")
    if isinstance(disk, dict) and isinstance(disk.get("used_pct"), (int, float)):
        rows.append(("Disk", f"{progress_bar(disk['used_pct'] / 100.0, 18, theme)}  {disk.get('free_gib', 0):.1f} GiB free"))
    soak = data.get("latest_soak")
    if isinstance(soak, dict) and soak.get("path"):
        alerts = soak.get("alerts") or []
        state = "ok" if not alerts else "warn"
        rows.append(("Latest Soak", f"{theme.badge('OK' if not alerts else f'{len(alerts)} ALERT', state)} {Path(str(soak['path'])).name}"))
    else:
        rows.append(("Latest Soak", theme.dim("none")))
    if not rows and isinstance(data.get("summary"), str):
        return f"{theme.badge('STATUS', 'ok')} {data['summary']}"
    return render_kv_card("MetaFlux Status", rows, theme)


def _format_audit(data: dict[str, Any], theme: ColorTheme) -> str:
    sections: list[str] = []
    if isinstance(data.get("symbols"), dict):
        sym_rows = []
        for key, info in data["symbols"].items():
            if isinstance(info, dict):
                sym_rows.append((
                    key,
                    str(info.get("implemented", 0)),
                    str(info.get("typed_stub", 0)),
                    str(info.get("total", 0)),
                ))
        if sym_rows:
            sections.append(render_section("CUDA / NVML Symbol Surface", theme))
            sections.append(render_table(("Surface", "Implemented", "Stub", "Total"), sym_rows, theme))
    if isinstance(data.get("elf"), dict):
        elf = data["elf"]
        rows = []
        for name in ("libcuda", "metafluxd"):
            info = elf.get(name)
            if isinstance(info, dict):
                ok = bool(info.get("ok"))
                detail = info.get("dt_needed", info.get("needed")) if name == "libcuda" else info.get("forbidden_undefined_symbols")
                rows.append((name, f"{theme.badge('OK' if ok else 'FAIL', 'ok' if ok else 'fail')} {detail}"))
        if rows:
            sections.append(render_kv_card("ELF Closure Audit", rows, theme))
    if isinstance(data.get("contributors"), dict):
        c = data["contributors"]
        ok = bool(c.get("ok"))
        rows = [
            ("Commits", str(c.get("commit_count", "?"))),
            ("Authors", ", ".join(map(str, c.get("unique_authors", [])))),
            ("Committers", ", ".join(map(str, c.get("unique_committers", [])))),
            ("Trailers", f"{theme.badge('CLEAN' if int(c.get('trailer_count', 0) or 0) == 0 else 'WARN', 'ok' if ok else 'warn')} {c.get('trailer_count', 0)}"),
        ]
        sections.append(render_kv_card("Contributor Audit", rows, theme))
    if sections:
        return "\n\n".join(sections)
    summary = data.get("summary")
    return str(summary) if isinstance(summary, str) and summary else ""


def _format_graph(data: dict[str, Any], theme: ColorTheme) -> str:
    checks = data.get("checks")
    if isinstance(checks, list) and checks:
        rows = []
        for item in checks:
            if isinstance(item, dict):
                rc = int(item.get("returncode", 0))
                rows.append((
                    str(item.get("profile", "")),
                    str(item.get("check", "")),
                    "DRY-RUN" if item.get("dry_run") else ("OK" if rc == 0 else f"FAIL({rc})"),
                    f"{item.get('duration_ms', 0)} ms",
                ))
        return "\n".join([
            render_section("11-Layer Component Graph", theme),
            render_table(("Profile", "Check", "Result", "Time"), rows, theme),
        ])
    return str(data.get("summary", ""))


def _format_check(data: dict[str, Any], theme: ColorTheme) -> str:
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        return str(data.get("summary", ""))
    rows = []
    for step in steps:
        if isinstance(step, dict):
            rc = int(step.get("exit_code", 0))
            state = "OK" if rc == 0 else f"FAIL({rc})"
            rows.append((str(step.get("name", "")), state, f"{step.get('duration_ms', 0)} ms", str(step.get("detail", ""))))
    overall = "PASS" if data.get("ok") else "FAIL"
    return "\n".join([
        f"{render_section('MetaFlux Unified Check', theme)}  {theme.badge(overall, 'ok' if data.get('ok') else 'fail')}",
        render_table(("Step", "Status", "Time", "Detail"), rows, theme),
    ])


def render_human(
    command: str,
    rc: int,
    data: dict[str, Any],
    errors: Sequence[str],
    *,
    theme: ColorTheme,
) -> str:
    """Format a structured command response for human terminal consumption."""
    raw_text = data.get("raw_text")
    if isinstance(raw_text, str):
        return raw_text if raw_text.endswith("\n") else raw_text + "\n"

    rendered = ""
    if command == "doctor":
        rendered = _format_doctor(data, theme)
    elif command in {"status", "ps"}:
        rendered = _format_status(data, theme)
    elif command == "audit":
        rendered = _format_audit(data, theme)
    elif command == "graph":
        rendered = _format_graph(data, theme)
    elif command == "check":
        rendered = _format_check(data, theme)

    if not rendered:
        summary = data.get("summary")
        if isinstance(summary, str) and summary:
            tag = "OK" if rc == 0 else f"EXIT {rc}"
            state = "dry-run" if data.get("dry_run") else ("ok" if rc == 0 else "fail")
            rendered = f"{theme.badge(tag, state)} {summary}"
        elif data:
            rows = [(k, str(v)) for k, v in data.items() if k != "raw_text"]
            rendered = render_kv_card(f"metaflux {command}", rows, theme)

    lines = [rendered] if rendered else []
    for err in errors:
        lines.append(f"{theme.red('error:')} {err}")
    return ("\n".join(lines) + "\n") if lines else ""


def config_paths(root: Path | None = None) -> list[Path]:
    """Return candidate optional CLI config files in low-to-high precedence order."""
    paths: list[Path] = []
    base = root if root is not None else repo_root()
    paths.append(base / ".metaflux.toml")
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        paths.append(Path(xdg) / "metaflux" / "cli.toml")
    else:
        paths.append(Path.home() / ".config" / "metaflux" / "cli.toml")
    return paths


def load_cli_config(root: Path | None = None) -> dict[str, Any]:
    """Load optional TOML CLI defaults (repo .metaflux.toml + XDG cli.toml)."""
    merged: dict[str, Any] = {}
    for path in config_paths(root):
        if not path.is_file():
            continue
        try:
            loaded = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise CliError(f"failed to parse CLI config {path}: {exc}", exit_code=2) from exc
        if isinstance(loaded, dict):
            for key, value in loaded.items():
                if isinstance(value, dict) and isinstance(merged.get(key), dict):
                    merged[key] = {**merged[key], **value}
                else:
                    merged[key] = value
    return merged
