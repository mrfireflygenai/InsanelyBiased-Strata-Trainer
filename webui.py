#!/usr/bin/env python3
"""Autonomous local Web UI for InsanelyBiased-Strata-Trainer (100% stdlib, zero third-party deps)."""
from __future__ import annotations

import argparse
import atexit
import collections
import datetime
import http.server
import json
import mimetypes
import os
import re
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "webui_assets"
RUNS_DIR = ROOT / "runs"
DATA_DIR = ROOT / "data"
RUNTIME_STATE_PATH = RUNS_DIR / ".webui_runtime.json"


def _resolve_executable(raw: str) -> Optional[str]:
    """Resolve a binary path or PATH command to an executable path, or None."""
    candidate = str(raw or "").strip()
    if not candidate:
        return None
    expanded = Path(candidate).expanduser()
    if expanded.is_file() and os.access(expanded, os.X_OK):
        return str(expanded)
    found = shutil.which(candidate)
    if found:
        return found
    return None


def _resolve_default_llama_server_bin() -> str:
    """Resolve default llama-server binary from LLAMA_SERVER_BIN or PATH."""
    env_bin = os.environ.get("LLAMA_SERVER_BIN", "").strip()
    if env_bin:
        resolved = _resolve_executable(env_bin)
        return resolved or env_bin
    return shutil.which("llama-server") or ""


def _get_model_search_dirs() -> List[Path]:
    """Return deduplicated directories to scan for base GGUF models."""
    dirs: List[Path] = []
    for var_name in ("STRATA_MODELS_DIR", "MODELS_DIR"):
        raw = os.environ.get(var_name, "").strip()
        if not raw:
            continue
        for entry in raw.split(os.pathsep):
            entry = entry.strip()
            if entry:
                dirs.append(Path(entry).expanduser())
    dirs.extend([ROOT / "models", ROOT])

    unique: List[Path] = []
    seen = set()
    for d in dirs:
        try:
            key = str(d.resolve())
        except OSError:
            key = str(d)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique

_DELTA_ERR_RE = re.compile(
    r"^\s*OK\s+(\S+)\s+gguf_rank=\s*(\d+)\s+delta_err=([0-9eE.+\-]+)(?:,\s*full_mm_err=([0-9eE.+\-]+))?"
)
_WRITE_SIZE_RE = re.compile(r"^\[Write\]\s+Saved\s+(.+?)\s+\(([0-9.]+)\s+MiB\)")


def _num(val: Any, default: Any, cast=float) -> Any:
    if val is None or val == "":
        return cast(default)
    return cast(val)


def _format_shell_cmd(cmd: List[str]) -> str:
    """Format a shell command grouping `-flag value` pairs onto clean continuation lines."""
    if not cmd:
        return ""
    lines = [shlex.quote(cmd[0])]
    i = 1
    while i < len(cmd):
        tok = cmd[i]
        if tok.startswith("-") and i + 1 < len(cmd) and not cmd[i + 1].startswith("-"):
            lines.append(f"{shlex.quote(tok)} {shlex.quote(cmd[i + 1])}")
            i += 2
        else:
            lines.append(shlex.quote(tok))
            i += 1
    return " \\\n  ".join(lines)


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    # Check Linux /proc/<pid>/stat to exclude zombies
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            text = stat_path.read_text(encoding="utf-8", errors="ignore")
            rparen = text.rfind(")")
            if rparen != -1:
                state = text[rparen + 2 : rparen + 3]
                if state == "Z":
                    return False
        except OSError:
            pass
    return True


def _pid_matches_hint(pid: int, hint: str) -> bool:
    if not _pid_alive(pid):
        return False
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    if not cmdline_path.exists():
        return True
    try:
        raw = cmdline_path.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
        return hint in raw
    except OSError:
        return False


def _read_safetensors_metadata(path: Path) -> Dict[str, str]:
    """Read __metadata__ from a .safetensors header using stdlib only."""
    try:
        with path.open("rb") as f:
            hdr_len_bytes = f.read(8)
            if len(hdr_len_bytes) < 8:
                return {}
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            if hdr_len <= 0 or hdr_len > 64 * 1024 * 1024:
                return {}
            header = json.loads(f.read(hdr_len).decode("utf-8", errors="replace"))
            meta = header.get("__metadata__")
            if isinstance(meta, dict):
                return {str(k): str(v) for k, v in meta.items()}
    except Exception:
        pass
    return {}


def _parse_log_jsonl(path: Path) -> Dict[str, Any]:
    """Parse a train.py log.jsonl file into structured training telemetry."""
    steps: List[Dict[str, Any]] = []
    evals: List[Dict[str, Any]] = []
    start_info: Optional[Dict[str, Any]] = None
    final_info: Optional[Dict[str, Any]] = None
    done_info: Optional[Dict[str, Any]] = None
    raw_tail: Deque[str] = collections.deque(maxlen=400)
    seen_steps = set()

    if not path.exists():
        return {
            "steps": steps,
            "evals": evals,
            "start": start_info,
            "final": final_info,
            "done": done_info,
            "raw_lines": [],
        }

    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                raw_tail.append(s)
                if not s.startswith("{"):
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                ev = obj.get("event")
                if ev == "start":
                    start_info = obj
                elif ev == "eval":
                    evals.append(obj)
                elif ev == "final":
                    final_info = obj
                elif ev == "done":
                    done_info = obj
                elif "step" in obj and "ce" in obj:
                    key = (obj.get("step"), obj.get("tok"))
                    if key not in seen_steps:
                        seen_steps.add(key)
                        steps.append(obj)
    except OSError:
        pass

    return {
        "steps": steps,
        "evals": evals,
        "start": start_info,
        "final": final_info,
        "done": done_info,
        "raw_lines": list(raw_tail),
    }


def _find_base_ggufs() -> List[Dict[str, Any]]:
    """Scan common local directories and past run logs for base GGUF models."""
    found: Dict[str, Path] = {}

    # 1. Include GGUF paths referenced in past runs/*/log.jsonl
    if RUNS_DIR.exists():
        for log_file in RUNS_DIR.glob("*/log.jsonl"):
            parsed = _parse_log_jsonl(log_file)
            args = (parsed.get("start") or {}).get("args") or {}
            gguf = args.get("gguf")
            if gguf:
                p = Path(gguf)
                if p.exists() and p.is_file():
                    found[str(p.resolve())] = p

    # 2. Scan standard and env-configured model directories (up to depth 3)
    for base_dir in _get_model_search_dirs():
        if not base_dir.exists() or not base_dir.is_dir():
            continue
        base_str = str(base_dir.resolve())
        for root, dirs, files in os.walk(base_dir):
            rel_depth = Path(root).resolve().relative_to(Path(base_str)).parts
            # Skip hidden, runs, third_party, .venv
            dirs[:] = [
                d
                for d in dirs
                if not d.startswith(".") and d not in ("runs", "third_party", "csrc", "sidecars", "__pycache__")
            ]
            if len(rel_depth) > 3:
                dirs[:] = []
                continue
            for fn in files:
                if fn.lower().endswith(".gguf"):
                    p = Path(root) / fn
                    try:
                        rp = str(p.resolve())
                    except OSError:
                        rp = str(p)
                    if rp not in found:
                        found[rp] = p

    items = []
    for rp, p in found.items():
        try:
            st = p.stat()
            size_gb = round(st.st_size / (1024**3), 2)
        except OSError:
            size_gb = 0.0
        name = p.name
        is_mmproj = "mmproj" in name.lower() or "lora" in name.lower()
        priority = 0 if "qwen4" in name.lower() else (2 if is_mmproj else 1)
        items.append(
            {
                "path": str(p),
                "name": name,
                "parent": p.parent.name,
                "size_gb": size_gb,
                "_priority": priority,
            }
        )
    items.sort(key=lambda x: (x["_priority"], -x["size_gb"], x["name"].lower()))
    for it in items:
        it.pop("_priority", None)
    return items


def _find_lora_ggufs() -> List[Dict[str, Any]]:
    """Scan runs/ recursively for exported *.gguf LoRA adapters."""
    items: List[Dict[str, Any]] = []
    if not RUNS_DIR.exists():
        return items
    for p in sorted(RUNS_DIR.rglob("*.gguf")):
        if not p.is_file():
            continue
        try:
            st = p.stat()
            size_mb = round(st.st_size / (1024 * 1024), 2)
            mtime = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            mtime_ts = st.st_mtime
        except OSError:
            size_mb, mtime, mtime_ts = 0.0, "", 0.0
        rel = str(p.relative_to(ROOT))
        run_name = p.parent.name if p.parent != RUNS_DIR else ""
        items.append(
            {
                "path": str(p),
                "rel_path": rel,
                "run_name": run_name,
                "name": p.name,
                "size_mb": size_mb,
                "mtime": mtime,
                "mtime_ts": mtime_ts,
            }
        )
    items.sort(key=lambda x: -x["mtime_ts"])
    return items


def _find_datasets() -> List[Dict[str, Any]]:
    """Scan data/ for .txt and .jsonl dataset files."""
    items: List[Dict[str, Any]] = []
    if not DATA_DIR.exists():
        return items
    for p in sorted(DATA_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".txt", ".jsonl"):
            try:
                size_kb = round(p.stat().st_size / 1024.0, 1)
            except OSError:
                size_kb = 0.0
            items.append(
                {
                    "path": str(p.relative_to(ROOT)),
                    "abs_path": str(p),
                    "name": p.name,
                    "size_kb": size_kb,
                }
            )
    return items


def _find_runs() -> List[Dict[str, Any]]:
    """List existing run directories in runs/."""
    items: List[Dict[str, Any]] = []
    if not RUNS_DIR.exists():
        return items
    for d in sorted(RUNS_DIR.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        log_path = d / "log.jsonl"
        state_path = d / "state.pt"
        parsed = _parse_log_jsonl(log_path) if log_path.exists() else {}
        steps = parsed.get("steps") or []
        start_args = ((parsed.get("start") or {}).get("args") or {})
        last_step = steps[-1]["step"] if steps else 0
        last_tok = steps[-1]["tok"] if steps else 0
        if parsed.get("done"):
            last_step = parsed["done"].get("step", last_step)
            last_tok = parsed["done"].get("tok", last_tok)
        try:
            mtime_ts = log_path.stat().st_mtime if log_path.exists() else d.stat().st_mtime
        except OSError:
            mtime_ts = 0.0
        items.append(
            {
                "name": d.name,
                "path": str(d.relative_to(ROOT)),
                "has_log": log_path.exists(),
                "has_state": state_path.exists(),
                "last_step": last_step,
                "last_tok": last_tok,
                "model": start_args.get("model", ""),
                "gguf": start_args.get("gguf", ""),
                "done": bool(parsed.get("done")),
                "mtime_ts": mtime_ts,
            }
        )
    items.sort(key=lambda x: -x["mtime_ts"])
    return items


def _scan_checkpoints() -> List[Dict[str, Any]]:
    """Scan runs/ for all .safetensors checkpoints with metadata."""
    items: List[Dict[str, Any]] = []
    if not RUNS_DIR.exists():
        return items
    run_base_cache: Dict[str, str] = {}
    for p in RUNS_DIR.rglob("*.safetensors"):
        if not p.is_file():
            continue
        meta = _read_safetensors_metadata(p)
        try:
            st = p.stat()
            size_mb = round(st.st_size / (1024 * 1024), 2)
            mtime = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            mtime_ts = st.st_mtime
        except OSError:
            size_mb, mtime, mtime_ts = 0.0, "", 0.0

        run_dir = p.parent
        run_name = run_dir.name if run_dir != RUNS_DIR else ""
        if str(run_dir) not in run_base_cache:
            log_file = run_dir / "log.jsonl"
            parsed = _parse_log_jsonl(log_file) if log_file.exists() else {}
            run_base_cache[str(run_dir)] = str(((parsed.get("start") or {}).get("args") or {}).get("gguf") or "")

        step_str = meta.get("step", "")
        step_val: Optional[int] = int(step_str) if step_str.isdigit() else None
        tok_str = meta.get("tok", "")
        tok_val: Optional[int] = int(tok_str) if tok_str.isdigit() else None

        # Check existing GGUF exports in same directory
        sibling_ggufs = [g.name for g in sorted(run_dir.glob("*.gguf"))]
        suggested_out = str(run_dir / f"{run_name}-{p.stem}.gguf") if run_name else str(p.with_suffix(".gguf"))

        items.append(
            {
                "path": str(p),
                "rel_path": str(p.relative_to(ROOT)),
                "run_name": run_name,
                "name": p.name,
                "step": step_val,
                "tok": tok_val,
                "size_mb": size_mb,
                "mtime": mtime,
                "mtime_ts": mtime_ts,
                "model": meta.get("model", "qwen4"),
                "arm": meta.get("arm", "lora"),
                "lora_rank": meta.get("lora_rank", ""),
                "lora_alpha": meta.get("lora_alpha", ""),
                "lora_targets": meta.get("lora_targets", ""),
                "base_gguf_hint": run_base_cache[str(run_dir)],
                "sibling_ggufs": sibling_ggufs,
                "suggested_out": suggested_out,
            }
        )
    items.sort(key=lambda x: (-x["mtime_ts"], x["rel_path"]))
    return items


class GpuMonitor:
    """Background nvidia-smi poller with caching (1.5s interval)."""

    def __init__(self, interval_s: float = 1.5) -> None:
        self.interval_s = interval_s
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._data: Dict[str, Any] = {
            "ok": False,
            "name": "",
            "used_mib": 0.0,
            "total_mib": 0.0,
            "used_gb": 0.0,
            "total_gb": 0.0,
            "pct": 0.0,
            "temp_c": None,
            "updated_at": 0.0,
            "error": "Waiting for initial nvidia-smi poll...",
        }
        self._thread = threading.Thread(target=self._loop, name="gpu-monitor", daemon=True)

    def start(self) -> None:
        self._poll_once()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._data)

    def _poll_once(self) -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=3.0, text=True)
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if not lines:
                raise RuntimeError("Empty nvidia-smi output")
            parts = [p.strip() for p in lines[0].rsplit(",", 3)]
            if len(parts) < 4:
                raise RuntimeError(f"Unexpected nvidia-smi output: {lines[0]}")
            gpu_name = parts[0]
            used_mib = float(parts[1])
            total_mib = float(parts[2])
            try:
                temp_c: Optional[int] = int(round(float(parts[3])))
            except ValueError:
                temp_c = None
            used_gb = round(used_mib / 1024.0, 2)
            total_gb = round(total_mib / 1024.0, 2)
            pct = round((used_mib / max(total_mib, 1.0)) * 100.0, 1)
            snap = {
                "ok": True,
                "name": gpu_name,
                "used_mib": used_mib,
                "total_mib": total_mib,
                "used_gb": used_gb,
                "total_gb": total_gb,
                "pct": pct,
                "temp_c": temp_c,
                "updated_at": time.time(),
                "error": "",
            }
        except Exception as exc:
            snap = {
                "ok": False,
                "name": "",
                "used_mib": 0.0,
                "total_mib": 0.0,
                "used_gb": 0.0,
                "total_gb": 0.0,
                "pct": 0.0,
                "temp_c": None,
                "updated_at": time.time(),
                "error": str(exc),
            }
        with self._lock:
            self._data = snap

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._poll_once()


class ProcessManager:
    """Manages llama-server, train.py, and export_lora_gguf.py with OOM guard & PID persistence."""

    def __init__(self, gpu: Optional[GpuMonitor] = None) -> None:
        self._gpu = gpu
        self._lock = threading.RLock()
        self._stop_event = threading.Event()

        # Managed llama-server state
        self._srv_proc: Optional[subprocess.Popen] = None
        self._srv_pid: Optional[int] = None
        self._srv_pgid: Optional[int] = None
        self._srv_config: Dict[str, Any] = {}
        self._srv_cmd: List[str] = []
        self._srv_started_at: float = 0.0
        self._srv_status: str = "stopped"  # stopped | starting | ready | error
        self._srv_health_ok: bool = False
        self._srv_last_error: str = ""
        self._srv_logs: Deque[str] = collections.deque(maxlen=400)

        # Managed train.py state
        self._trn_proc: Optional[subprocess.Popen] = None
        self._trn_pid: Optional[int] = None
        self._trn_pgid: Optional[int] = None
        self._trn_config: Dict[str, Any] = {}
        self._trn_cmd: List[str] = []
        self._trn_run_name: str = ""
        self._trn_out_dir: str = ""
        self._trn_started_at: float = 0.0
        self._trn_status: str = "idle"  # idle | running | stopping | done | stopped | error
        self._trn_exit_code: Optional[int] = None
        self._trn_last_error: str = ""
        self._trn_logs: Deque[str] = collections.deque(maxlen=600)
        self._trn_steps: List[Dict[str, Any]] = []
        self._trn_evals: List[Dict[str, Any]] = []
        self._trn_seen_steps: set = set()
        self._trn_start_info: Optional[Dict[str, Any]] = None
        self._trn_final_info: Optional[Dict[str, Any]] = None
        self._trn_done_info: Optional[Dict[str, Any]] = None

        # Managed export_lora_gguf.py state
        self._exp_proc: Optional[subprocess.Popen] = None
        self._exp_pid: Optional[int] = None
        self._exp_pgid: Optional[int] = None
        self._exp_adapter: str = ""
        self._exp_base_gguf: str = ""
        self._exp_out_path: str = ""
        self._exp_cmd: List[str] = []
        self._exp_started_at: float = 0.0
        self._exp_status: str = "idle"  # idle | running | done | error
        self._exp_exit_code: Optional[int] = None
        self._exp_last_error: str = ""
        self._exp_output_size_mb: Optional[float] = None
        self._exp_delta_errors: List[Dict[str, Any]] = []
        self._exp_logs: Deque[str] = collections.deque(maxlen=400)

        # Sequential Auto A/B job (single-server guaranteed)
        self._ab_thread: Optional[threading.Thread] = None
        self._ab_cancel = threading.Event()
        self._ab_state: Dict[str, Any] = {
            "running": False,
            "phase": "",
            "error": "",
            "result_a": None,
            "result_b": None,
            "updated_at": 0.0,
        }

        self._restore_persisted_state()
        self._health_thread = threading.Thread(target=self._health_loop, name="health-loop", daemon=True)
        self._health_thread.start()

    def _vram_guard_label(self) -> str:
        if self._gpu is not None:
            snap = self._gpu.snapshot()
            if snap.get("ok") and float(snap.get("total_gb") or 0.0) > 0:
                return f"OOM Guard ({float(snap['total_gb']):.1f} GB VRAM)"
        return "OOM Guard (VRAM)"

    def _default_vram_budget(self) -> float:
        if self._gpu is not None:
            snap = self._gpu.snapshot()
            total_gb = float(snap.get("total_gb") or 0.0)
            if snap.get("ok") and total_gb > 0:
                return max(1.0, int(total_gb * 0.8 * 2) / 2)
        return 19.0

    # ------------------------------------------------------------------
    # Persistence across page reloads / webui restarts
    # ------------------------------------------------------------------
    def _save_state_locked(self) -> None:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "server": {
                "pid": self._srv_pid,
                "pgid": self._srv_pgid,
                "config": self._srv_config,
                "cmd": self._srv_cmd,
                "started_at": self._srv_started_at,
            },
            "training": {
                "pid": self._trn_pid,
                "pgid": self._trn_pgid,
                "config": self._trn_config,
                "cmd": self._trn_cmd,
                "run_name": self._trn_run_name,
                "out_dir": self._trn_out_dir,
                "started_at": self._trn_started_at,
            },
            "export": {
                "pid": self._exp_pid,
                "pgid": self._exp_pgid,
                "adapter": self._exp_adapter,
                "base_gguf": self._exp_base_gguf,
                "out_path": self._exp_out_path,
                "started_at": self._exp_started_at,
            },
        }
        tmp = RUNTIME_STATE_PATH.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(RUNTIME_STATE_PATH)
        except OSError:
            pass

    def _restore_persisted_state(self) -> None:
        if not RUNTIME_STATE_PATH.exists():
            return
        try:
            data = json.loads(RUNTIME_STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return

        srv = data.get("server") or {}
        if srv.get("pid") and _pid_matches_hint(int(srv["pid"]), "llama-server"):
            self._srv_pid = int(srv["pid"])
            self._srv_pgid = int(srv.get("pgid") or self._srv_pid)
            self._srv_config = srv.get("config") or {}
            self._srv_cmd = srv.get("cmd") or []
            self._srv_started_at = float(srv.get("started_at") or time.time())
            self._srv_status = "starting"
            self._srv_logs.append(f"[webui] Restored tracked llama-server process (PID {self._srv_pid})")
        elif srv.get("config"):
            self._srv_config = srv.get("config") or {}

        trn = data.get("training") or {}
        if trn.get("pid") and _pid_matches_hint(int(trn["pid"]), "train.py"):
            self._trn_pid = int(trn["pid"])
            self._trn_pgid = int(trn.get("pgid") or self._trn_pid)
            self._trn_config = trn.get("config") or {}
            self._trn_cmd = trn.get("cmd") or []
            self._trn_run_name = str(trn.get("run_name") or "")
            self._trn_out_dir = str(trn.get("out_dir") or "")
            self._trn_started_at = float(trn.get("started_at") or time.time())
            self._trn_status = "running"
            self._trn_logs.append(f"[webui] Restored tracked train.py process (PID {self._trn_pid})")
            if self._trn_out_dir:
                self._load_training_jsonl_locked(Path(self._trn_out_dir) / "log.jsonl")
        elif trn.get("config"):
            self._trn_config = trn.get("config") or {}
            self._trn_run_name = str(trn.get("run_name") or "")
            self._trn_out_dir = str(trn.get("out_dir") or "")

    # ------------------------------------------------------------------
    # Low-level process lifecycle helpers
    # ------------------------------------------------------------------
    def _is_server_alive_locked(self) -> bool:
        if self._srv_proc is not None:
            if self._srv_proc.poll() is None:
                return True
            self._srv_proc = None
            self._srv_pid = None
            self._srv_pgid = None
            if self._srv_status not in ("stopped", "error"):
                self._srv_status = "stopped"
            self._srv_health_ok = False
            self._save_state_locked()
            return False
        if self._srv_pid is not None:
            if _pid_alive(self._srv_pid):
                return True
            self._srv_pid = None
            self._srv_pgid = None
            self._srv_status = "stopped"
            self._srv_health_ok = False
            self._save_state_locked()
            return False
        return False

    def _is_training_alive_locked(self) -> bool:
        if self._trn_proc is not None:
            if self._trn_proc.poll() is None:
                return True
            rc = self._trn_proc.returncode
            self._trn_exit_code = rc
            self._trn_proc = None
            self._trn_pid = None
            self._trn_pgid = None
            if self._trn_status == "stopping":
                self._trn_status = "stopped"
            elif rc == 0:
                self._trn_status = "done"
            else:
                self._trn_status = "error"
                if not self._trn_last_error:
                    self._trn_last_error = f"train.py exited with code {rc}"
            self._save_state_locked()
            return False
        if self._trn_pid is not None:
            if _pid_alive(self._trn_pid):
                return True
            self._trn_pid = None
            self._trn_pgid = None
            if self._trn_status == "running":
                self._trn_status = "done"
            self._save_state_locked()
            return False
        return False

    def _is_export_alive_locked(self) -> bool:
        if self._exp_proc is not None:
            if self._exp_proc.poll() is None:
                return True
            rc = self._exp_proc.returncode
            self._exp_exit_code = rc
            self._exp_proc = None
            self._exp_pid = None
            self._exp_pgid = None
            self._exp_status = "done" if rc == 0 else "error"
            self._save_state_locked()
            return False
        if self._exp_pid is not None:
            if _pid_alive(self._exp_pid):
                return True
            self._exp_pid = None
            self._exp_pgid = None
            if self._exp_status == "running":
                self._exp_status = "done"
            self._save_state_locked()
            return False
        return False

    def _terminate_pid_group(
        self,
        proc: Optional[subprocess.Popen],
        pid: Optional[int],
        pgid: Optional[int],
        first_sig: int = signal.SIGTERM,
        grace_s: float = 5.0,
    ) -> None:
        target_pid = proc.pid if proc is not None else pid
        if not target_pid:
            return
        target_pgid = pgid or target_pid

        def _send(sig: int) -> None:
            try:
                os.killpg(target_pgid, sig)
            except ProcessLookupError:
                pass
            except PermissionError:
                try:
                    os.kill(target_pid, sig)
                except OSError:
                    pass
            except OSError:
                try:
                    os.kill(target_pid, sig)
                except OSError:
                    pass

        _send(first_sig)
        deadline = time.time() + grace_s
        while time.time() < deadline:
            if proc is not None:
                if proc.poll() is not None:
                    return
            elif not _pid_alive(target_pid):
                return
            time.sleep(0.1)

        if first_sig != signal.SIGTERM:
            _send(signal.SIGTERM)
            deadline = time.time() + 2.5
            while time.time() < deadline:
                if proc is not None:
                    if proc.poll() is not None:
                        return
                elif not _pid_alive(target_pid):
                    return
                time.sleep(0.1)

        _send(signal.SIGKILL)
        if proc is not None:
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Health & restored log polling loop
    # ------------------------------------------------------------------
    def _check_server_health(self, port: int) -> Tuple[bool, str]:
        url = f"http://127.0.0.1:{port}/health"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=1.2) as resp:
                if resp.status == 200:
                    return True, "ready"
                return False, "starting"
        except urllib.error.HTTPError as he:
            if he.code == 503:
                return False, "starting"
            return False, "starting"
        except Exception:
            return False, "starting"

    def _health_loop(self) -> None:
        while not self._stop_event.wait(1.0):
            srv_port: Optional[int] = None
            restored_trn_log: Optional[Path] = None
            with self._lock:
                if self._is_server_alive_locked():
                    srv_port = int(self._srv_config.get("port") or 8080)
                if self._is_training_alive_locked() and self._trn_proc is None and self._trn_out_dir:
                    restored_trn_log = Path(self._trn_out_dir) / "log.jsonl"
                self._is_export_alive_locked()

            if srv_port is not None:
                ok, st = self._check_server_health(srv_port)
                with self._lock:
                    if self._is_server_alive_locked():
                        self._srv_health_ok = ok
                        self._srv_status = st

            if restored_trn_log is not None and restored_trn_log.exists():
                with self._lock:
                    self._load_training_jsonl_locked(restored_trn_log)

    # ------------------------------------------------------------------
    # llama-server command builder & controls
    # ------------------------------------------------------------------
    @staticmethod
    def build_llama_server_cmd(cfg: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
        raw_bin = str(cfg.get("binary") or "").strip()
        binary = raw_bin or _resolve_default_llama_server_bin() or "llama-server"
        resolved_bin = _resolve_executable(binary)
        if resolved_bin:
            binary = resolved_bin
        model_path = str(cfg.get("model_path") or "").strip()
        lora_path = str(cfg.get("lora_path") or "").strip()
        lora_scale = round(_num(cfg.get("lora_scale"), 0.7, float), 4)
        override_kv_qwen35 = bool(cfg.get("override_kv_qwen35", True))
        ctx_size = _num(cfg.get("ctx_size"), 8192, int)
        ngl = _num(cfg.get("ngl"), 99, int)
        port = _num(cfg.get("port"), 8080, int)
        ot_flags = str(cfg.get("ot_flags") or "").strip()
        extra_args = str(cfg.get("extra_args") or "").strip()

        norm = {
            "binary": binary,
            "model_path": model_path,
            "lora_path": lora_path,
            "lora_scale": lora_scale,
            "override_kv_qwen35": override_kv_qwen35,
            "ctx_size": ctx_size,
            "ngl": ngl,
            "port": port,
            "ot_flags": ot_flags,
            "extra_args": extra_args,
        }

        cmd = [
            binary,
            "-m",
            model_path,
            "-c",
            str(ctx_size),
            "-ngl",
            str(ngl),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        if override_kv_qwen35:
            cmd.extend(["--override-kv", "tokenizer.ggml.pre=str:qwen35"])
        if lora_path:
            cmd.extend(["--lora-scaled", f"{lora_path}:{lora_scale:g}"])
        if ot_flags:
            tokens = shlex.split(ot_flags)
            i = 0
            while i < len(tokens):
                tok = tokens[i]
                if tok in ("-ot", "--override-tensor") and i + 1 < len(tokens):
                    cmd.extend(["-ot", tokens[i + 1]])
                    i += 2
                elif tok.startswith("-ot="):
                    cmd.extend(["-ot", tok[4:]])
                    i += 1
                else:
                    cmd.extend(["-ot", tok])
                    i += 1
        if extra_args:
            cmd.extend(shlex.split(extra_args))

        return cmd, norm

    def start_server(self, cfg: Dict[str, Any], allow_during_ab: bool = False) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            if self._is_training_alive_locked():
                return 409, {
                    "error": (
                        f"{self._vram_guard_label()}: train.py is currently running (PID {self._trn_pid}). "
                        "Stop training before starting llama-server."
                    )
                }
            if not allow_during_ab and self._ab_state.get("running"):
                return 409, {"error": "An automatic A/B test is currently running. Wait for it to finish or cancel it."}
            if self._is_server_alive_locked():
                return 409, {
                    "error": f"llama-server is already running (PID {self._srv_pid}, port {self._srv_config.get('port')})."
                }

            try:
                cmd, norm = self.build_llama_server_cmd(cfg)
            except Exception as exc:
                return 400, {"error": f"Invalid llama-server parameters: {exc}"}

            resolved_bin = _resolve_executable(norm["binary"])
            if not resolved_bin:
                return 400, {
                    "error": (
                        f"llama-server binary not found or not executable: {norm['binary']}. "
                        "Add llama-server to PATH, set LLAMA_SERVER_BIN, or enter the full path in the UI."
                    )
                }
            norm["binary"] = resolved_bin
            cmd[0] = resolved_bin
            if not norm["model_path"] or not Path(norm["model_path"]).exists():
                return 400, {"error": f"Base GGUF model file not found: {norm['model_path'] or '(empty)'}"}
            if norm["lora_path"] and not Path(norm["lora_path"]).exists():
                return 400, {"error": f"LoRA GGUF file not found: {norm['lora_path']}"}

            # Verify target port is free so we don't collide with unrelated services
            if not _is_port_free("127.0.0.1", norm["port"]):
                return 409, {
                    "error": f"Port {norm['port']} is already in use by another process. Choose a different port."
                }

            self._srv_logs.clear()
            self._srv_last_error = ""
            self._srv_health_ok = False
            self._srv_config = norm
            self._srv_cmd = cmd
            self._srv_logs.append(f"[webui] Starting: {' '.join(shlex.quote(c) for c in cmd)}")

            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except Exception as exc:
                self._srv_status = "error"
                self._srv_last_error = str(exc)
                return 500, {"error": f"Failed to start llama-server: {exc}"}

            self._srv_proc = proc
            self._srv_pid = proc.pid
            try:
                self._srv_pgid = os.getpgid(proc.pid)
            except OSError:
                self._srv_pgid = proc.pid
            self._srv_started_at = time.time()
            self._srv_status = "starting"
            self._save_state_locked()

            t = threading.Thread(target=self._read_server_output, args=(proc,), name="srv-stdout", daemon=True)
            t.start()

            return 200, {"ok": True, "pid": proc.pid, "port": norm["port"], "cmd": cmd}

    def _read_server_output(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                txt = line.rstrip("\r\n")
                with self._lock:
                    self._srv_logs.append(txt)
        except Exception:
            pass
        finally:
            rc = proc.wait()
            with self._lock:
                if self._srv_proc is proc:
                    self._srv_proc = None
                    self._srv_pid = None
                    self._srv_pgid = None
                    self._srv_health_ok = False
                    if self._srv_status != "stopped":
                        if rc != 0 and rc != -signal.SIGTERM:
                            self._srv_status = "error"
                            self._srv_last_error = f"llama-server exited with code {rc}"
                        else:
                            self._srv_status = "stopped"
                    self._srv_logs.append(f"[webui] llama-server stopped (exit code {rc})")
                    self._save_state_locked()

    def stop_server(self) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            proc = self._srv_proc
            pid = self._srv_pid
            pgid = self._srv_pgid
            if not proc and not pid:
                self._srv_status = "stopped"
                self._srv_health_ok = False
                return 200, {"ok": True, "message": "llama-server is already stopped"}
            self._srv_status = "stopped"
            self._srv_health_ok = False
            self._srv_logs.append(f"[webui] Stopping llama-server (PID {pid})...")

        self._terminate_pid_group(proc, pid, pgid, first_sig=signal.SIGTERM, grace_s=6.0)

        with self._lock:
            if self._srv_proc is proc:
                self._srv_proc = None
            self._srv_pid = None
            self._srv_pgid = None
            self._srv_status = "stopped"
            self._srv_health_ok = False
            self._save_state_locked()

        return 200, {"ok": True, "message": "llama-server stopped"}

    def restart_server(self, cfg: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            if self._is_training_alive_locked():
                return 409, {
                    "error": (
                        f"{self._vram_guard_label()}: train.py is currently running (PID {self._trn_pid}). "
                        "Restarting llama-server is blocked."
                    )
                }
            if self._ab_state.get("running"):
                return 409, {"error": "An automatic A/B test is currently running. Wait for it to finish or cancel it."}
        self.stop_server()
        # Brief pause so CUDA driver & socket release cleanly
        time.sleep(0.4)
        return self.start_server(cfg)

    def generate_server_script(self, cfg: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        try:
            cmd, norm = self.build_llama_server_cmd(cfg)
        except Exception as exc:
            return 400, {"error": f"Invalid parameters: {exc}"}
        if not norm["model_path"]:
            return 400, {"error": "Please specify the base GGUF model path."}

        out_path = ROOT / "run_server.sh"
        pretty_args = _format_shell_cmd(cmd)
        lora_desc = f"{norm['lora_path']} (scale={norm['lora_scale']:g})" if norm["lora_path"] else "None"
        script = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n\n"
            f"# Generated by InsanelyBiased-Strata-Trainer WebUI on {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"# Base GGUF: {norm['model_path']}\n"
            f"# LoRA:      {lora_desc}\n"
            f"# Endpoint:  http://127.0.0.1:{norm['port']}/v1/chat/completions\n\n"
            f"exec {pretty_args} \"$@\"\n"
        )
        try:
            out_path.write_text(script, encoding="utf-8")
            out_path.chmod(0o755)
        except OSError as exc:
            return 500, {"error": f"Failed to write {out_path}: {exc}"}
        return 200, {"ok": True, "path": str(out_path), "rel_path": "run_server.sh", "script": script}

    # ------------------------------------------------------------------
    # Chat completion proxy & Sequential Single-Server A/B Test
    # ------------------------------------------------------------------
    def chat_completion(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            alive = self._is_server_alive_locked()
            cfg = dict(self._srv_config)
            port = int(payload.get("port") or cfg.get("port") or 8080)

        if not alive:
            return 409, {"error": "llama-server is not running. Start the server on Tab 1 before sending a prompt."}

        system_prompt = str(payload.get("system_prompt") or "").strip()
        user_prompt = str(payload.get("prompt") or "").strip()
        if not user_prompt:
            return 400, {"error": "Please enter a prompt."}

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        req_body: Dict[str, Any] = {
            "messages": messages,
            "temperature": _num(payload.get("temperature"), 0.7, float),
            "top_p": _num(payload.get("top_p"), 0.9, float),
            "max_tokens": _num(payload.get("max_tokens"), 512, int),
            "stream": False,
        }
        seed_raw = payload.get("seed")
        if seed_raw not in (None, ""):
            req_body["seed"] = int(seed_raw)

        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        data_bytes = json.dumps(req_body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=300.0) as resp:
                body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as he:
            err_body = he.read().decode("utf-8", errors="replace")
            return 502, {"error": f"llama-server HTTP {he.code}: {err_body[:400]}"}
        except Exception as exc:
            return 502, {"error": f"Failed to connect to llama-server ({url}): {exc}"}
        elapsed_s = max(time.perf_counter() - t0, 1e-6)

        try:
            res = json.loads(body)
        except json.JSONDecodeError:
            return 502, {"error": f"Invalid JSON from llama-server: {body[:300]}"}

        choice = (res.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        finish_reason = choice.get("finish_reason") or ""
        usage = res.get("usage") or {}
        timings = res.get("timings") or {}

        comp_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
        tok_s = float(timings.get("predicted_per_second") or 0.0)
        if tok_s <= 0.0 and comp_tokens > 0:
            tok_s = comp_tokens / elapsed_s

        lora_path = str(cfg.get("lora_path") or "")
        lora_scale = cfg.get("lora_scale", 0.7)
        lora_label = f"{Path(lora_path).name} @ {float(lora_scale):g}" if lora_path else "No LoRA (Base)"
        model_label = Path(str(cfg.get("model_path") or "")).name if cfg.get("model_path") else ""

        return 200, {
            "ok": True,
            "content": content,
            "reasoning_content": reasoning,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
            "tok_s": round(tok_s, 1),
            "elapsed_s": round(elapsed_s, 2),
            "seed": req_body.get("seed"),
            "lora_label": lora_label,
            "model_label": model_label,
            "timestamp": time.strftime("%H:%M:%S"),
        }

    def start_auto_ab(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        """Run Base (no LoRA) then LoRA sequentially on ONE llama-server instance (OOM-safe)."""
        with self._lock:
            if self._is_training_alive_locked():
                return 409, {
                    "error": f"{self._vram_guard_label()}: train.py is currently running (PID {self._trn_pid})."
                }
            if self._ab_state.get("running"):
                return 409, {"error": "An automatic A/B test is already running."}

            server_cfg = dict(payload.get("server_config") or self._srv_config)
            if not server_cfg.get("model_path"):
                return 400, {"error": "Please specify the base GGUF model path."}
            if not server_cfg.get("lora_path"):
                return 400, {"error": "Select a LoRA adapter (*.gguf) to compare against the base model."}
            if not str(payload.get("prompt") or "").strip():
                return 400, {"error": "Please enter a prompt for the A/B test."}

            self._ab_cancel.clear()
            self._ab_state = {
                "running": True,
                "phase": "Preparing A/B (1 server): stopping current instance...",
                "error": "",
                "result_a": None,
                "result_b": None,
                "updated_at": time.time(),
            }
            t = threading.Thread(
                target=self._run_auto_ab_worker,
                args=(server_cfg, dict(payload)),
                name="auto-ab",
                daemon=True,
            )
            self._ab_thread = t
            t.start()
            return 200, {"ok": True, "message": "Sequential automatic A/B test started"}

    def cancel_auto_ab(self) -> Tuple[int, Dict[str, Any]]:
        self._ab_cancel.set()
        with self._lock:
            if self._ab_state.get("running"):
                self._ab_state["phase"] = "Cancelling A/B test..."
        return 200, {"ok": True}

    def _wait_server_ready(self, port: int, timeout_s: float = 240.0) -> Tuple[bool, str]:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self._ab_cancel.is_set() or self._stop_event.is_set():
                return False, "Cancelled by user"
            with self._lock:
                if not self._is_server_alive_locked():
                    return False, self._srv_last_error or "llama-server exited while loading the model"
            ok, _ = self._check_server_health(port)
            if ok:
                with self._lock:
                    self._srv_health_ok = True
                    self._srv_status = "ready"
                return True, ""
            time.sleep(0.5)
        return False, f"Timed out waiting for llama-server readiness ({int(timeout_s)}s)"

    def _set_ab_phase(self, phase: str, **extra: Any) -> None:
        with self._lock:
            self._ab_state["phase"] = phase
            self._ab_state["updated_at"] = time.time()
            for k, v in extra.items():
                self._ab_state[k] = v

    def _run_auto_ab_worker(self, server_cfg: Dict[str, Any], chat_payload: Dict[str, Any]) -> None:
        port = int(server_cfg.get("port") or 8080)
        try:
            # Step 1: Stop any running instance, start Base (no LoRA)
            self.stop_server()
            time.sleep(0.4)
            if self._ab_cancel.is_set():
                raise RuntimeError("Cancelled by user")

            base_cfg = dict(server_cfg)
            base_cfg["lora_path"] = ""
            self._set_ab_phase("Step 1/4: Starting base model (No LoRA)...")
            code, resp = self.start_server(base_cfg, allow_during_ab=True)
            if code != 200:
                raise RuntimeError(resp.get("error") or "Failed to start base model")

            ready, err = self._wait_server_ready(port)
            if not ready:
                raise RuntimeError(err)

            # Step 2: Generate A (Base)
            self._set_ab_phase("Step 2/4: Generating Column A (Base / No LoRA)...")
            code, res_a = self.chat_completion(chat_payload)
            if code != 200:
                raise RuntimeError(res_a.get("error") or "Base model generation failed")
            self._set_ab_phase("Step 3/4: Stopping base server and starting with LoRA...", result_a=res_a)

            if self._ab_cancel.is_set():
                raise RuntimeError("Cancelled by user")

            # Step 3: Stop Base, start LoRA (strictly sequential — never 2 servers!)
            self.stop_server()
            time.sleep(0.5)
            code, resp = self.start_server(server_cfg, allow_during_ab=True)
            if code != 200:
                raise RuntimeError(resp.get("error") or "Failed to start server with LoRA")

            ready, err = self._wait_server_ready(port)
            if not ready:
                raise RuntimeError(err)

            # Step 4: Generate B (LoRA)
            self._set_ab_phase("Step 4/4: Generating Column B (With LoRA)...")
            code, res_b = self.chat_completion(chat_payload)
            if code != 200:
                raise RuntimeError(res_b.get("error") or "LoRA generation failed")

            self._set_ab_phase("Done: Base (A) vs LoRA (B) comparison complete", running=False, result_b=res_b)
        except Exception as exc:
            self._set_ab_phase("Error / cancelled", running=False, error=str(exc))

    # ------------------------------------------------------------------
    # train.py command builder & controls
    # ------------------------------------------------------------------
    @staticmethod
    def build_train_cmd(cfg: Dict[str, Any], default_vram_budget: float = 19.0) -> Tuple[List[str], Dict[str, Any], str, Path]:
        model = str(cfg.get("model") or "qwen4").strip()
        if model not in ("qwen4", "ling"):
            raise ValueError(f"Unsupported model: {model}")

        run_name = str(cfg.get("run_name") or "").strip()
        run_name = re.sub(r"[^a-zA-Z0-9._\-]+", "-", run_name).strip("-")
        if not run_name:
            raise ValueError("Please specify a run name (run_name).")
        out_dir = RUNS_DIR / run_name

        arm = str(cfg.get("arm") or ("lora" if model == "qwen4" else "loop")).strip()
        gguf = str(cfg.get("gguf") or "").strip()
        tokenizer = str(cfg.get("tokenizer") or "").strip()
        train_txt = str(cfg.get("train_txt") or "").strip()
        eval_txt = str(cfg.get("eval_txt") or "").strip()

        epochs = _num(cfg.get("epochs"), 0.0, float)
        budget = _num(cfg.get("budget"), 2e6, float)
        lr = _num(cfg.get("lr"), 1e-4, float)
        warm = _num(cfg.get("warm"), 0.05, float)
        pack_len = _num(cfg.get("pack_len"), 2048, int)
        accum = _num(cfg.get("accum"), 2, int)
        lora_rank = _num(cfg.get("lora_rank"), 16, int)
        lora_alpha = _num(cfg.get("lora_alpha"), 32.0, float)
        lora_targets = str(cfg.get("lora_targets") or "attn,shared").strip()
        vram_budget = _num(cfg.get("vram_budget"), default_vram_budget, float)
        moe_kernel = str(cfg.get("moe_kernel") or "fused").strip()
        loss_kernel = str(cfg.get("loss_kernel") or "fused").strip()
        deterministic = bool(cfg.get("deterministic", False))
        eval_at = str(cfg.get("eval_at") if cfg.get("eval_at") is not None else "0").strip()
        ckpt_every = _num(cfg.get("ckpt_every"), 50, int)
        max_steps = _num(cfg.get("max_steps"), 0, int)
        init_seed = _num(cfg.get("init_seed"), 1, int)
        data_seed = _num(cfg.get("data_seed"), 1, int)
        ce_w = _num(cfg.get("ce_w"), 1.0, float)
        kd_w = _num(cfg.get("kd_w"), 1.0, float)

        # Ling-specific args
        rank = _num(cfg.get("rank"), 64, int)
        ctl_rank = _num(cfg.get("ctl_rank"), 128, int)
        router_rank = _num(cfg.get("router_rank"), 0, int)
        site_kind = str(cfg.get("site_kind") or "lowrank").strip()
        down_lr_mult = _num(cfg.get("down_lr_mult"), 4.0, float)
        q_lr_mult = _num(cfg.get("q_lr_mult"), 1.0, float)
        experts = str(cfg.get("experts") or "").strip()
        caches = str(cfg.get("caches") or "train.pt").strip()
        eval_per_group = _num(cfg.get("eval_per_group"), 40, int)

        norm = {
            "model": model,
            "arm": arm,
            "run_name": run_name,
            "gguf": gguf,
            "tokenizer": tokenizer,
            "train_txt": train_txt,
            "eval_txt": eval_txt,
            "epochs": epochs,
            "budget": budget,
            "lr": lr,
            "warm": warm,
            "pack_len": pack_len,
            "accum": accum,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "lora_targets": lora_targets,
            "vram_budget": vram_budget,
            "moe_kernel": moe_kernel,
            "loss_kernel": loss_kernel,
            "deterministic": deterministic,
            "eval_at": eval_at,
            "ckpt_every": ckpt_every,
            "max_steps": max_steps,
            "init_seed": init_seed,
            "data_seed": data_seed,
            "ce_w": ce_w,
            "kd_w": kd_w,
            "rank": rank,
            "ctl_rank": ctl_rank,
            "router_rank": router_rank,
            "site_kind": site_kind,
            "down_lr_mult": down_lr_mult,
            "q_lr_mult": q_lr_mult,
            "experts": experts,
            "caches": caches,
            "eval_per_group": eval_per_group,
        }

        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "train.py"),
            "--model",
            model,
            "--arm",
            arm,
            "--out",
            f"runs/{run_name}",
            "--lr",
            f"{lr:g}",
            "--warm",
            f"{warm:g}",
            "--pack-len",
            str(pack_len),
            "--accum",
            str(accum),
            "--moe-kernel",
            moe_kernel,
            "--loss-kernel",
            loss_kernel,
            "--ckpt-every",
            str(ckpt_every),
            "--init-seed",
            str(init_seed),
            "--data-seed",
            str(data_seed),
            "--eval-at",
            eval_at,
        ]

        if model == "qwen4":
            if not gguf:
                raise ValueError("--gguf is required for the qwen4 model.")
            cmd.extend([
                "--gguf",
                gguf,
                "--lora-rank",
                str(lora_rank),
                "--lora-alpha",
                f"{lora_alpha:g}",
                "--lora-targets",
                lora_targets,
                "--vram-budget",
                f"{vram_budget:g}",
            ])
        else:
            cmd.extend([
                "--rank",
                str(rank),
                "--ctl-rank",
                str(ctl_rank),
                "--router-rank",
                str(router_rank),
                "--site-kind",
                site_kind,
                "--down-lr-mult",
                f"{down_lr_mult:g}",
                "--q-lr-mult",
                f"{q_lr_mult:g}",
                "--caches",
                caches,
                "--eval-per-group",
                str(eval_per_group),
            ])
            if experts:
                cmd.extend(["--experts", experts])

        if tokenizer:
            cmd.extend(["--tokenizer", tokenizer])
        if train_txt:
            cmd.extend(["--train-txt", train_txt])
        if eval_txt:
            cmd.extend(["--eval-txt", eval_txt])
        if epochs > 0:
            cmd.extend(["--epochs", f"{epochs:g}"])
        else:
            cmd.extend(["--budget", f"{budget:g}"])
        if max_steps > 0:
            cmd.extend(["--max-steps", str(max_steps)])
        if deterministic:
            cmd.append("--deterministic")
        if ce_w != 1.0:
            cmd.extend(["--ce-w", f"{ce_w:g}"])
        if kd_w != 1.0 and not train_txt:
            cmd.extend(["--kd-w", f"{kd_w:g}"])

        return cmd, norm, run_name, out_dir

    def _load_training_jsonl_locked(self, log_path: Path) -> None:
        parsed = _parse_log_jsonl(log_path)
        self._trn_steps = parsed["steps"]
        self._trn_evals = parsed["evals"]
        self._trn_seen_steps = {(s.get("step"), s.get("tok")) for s in self._trn_steps}
        if parsed["start"]:
            self._trn_start_info = parsed["start"]
        if parsed["final"]:
            self._trn_final_info = parsed["final"]
        if parsed["done"]:
            self._trn_done_info = parsed["done"]
        if not self._trn_logs and parsed["raw_lines"]:
            for ln in parsed["raw_lines"][-200:]:
                self._trn_logs.append(ln)

    def _ingest_train_line_locked(self, line: str) -> None:
        self._trn_logs.append(line)
        s = line.strip()
        if not s.startswith("{"):
            return
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            return
        ev = obj.get("event")
        if ev == "start":
            self._trn_start_info = obj
        elif ev == "eval":
            self._trn_evals.append(obj)
        elif ev == "final":
            self._trn_final_info = obj
        elif ev == "done":
            self._trn_done_info = obj
        elif "step" in obj and "ce" in obj:
            key = (obj.get("step"), obj.get("tok"))
            if key not in self._trn_seen_steps:
                self._trn_seen_steps.add(key)
                self._trn_steps.append(obj)

    def start_training(self, cfg: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            if self._is_server_alive_locked() or self._ab_state.get("running"):
                return 409, {
                    "error": (
                        f"{self._vram_guard_label()}: llama-server is currently running (PID {self._srv_pid}). "
                        "Stop the server on Tab 1 before starting training."
                    )
                }
            if self._is_training_alive_locked():
                return 409, {
                    "error": f"Training is already running (run={self._trn_run_name}, PID {self._trn_pid})."
                }

            try:
                cmd, norm, run_name, out_dir = self.build_train_cmd(cfg, default_vram_budget=self._default_vram_budget())
            except Exception as exc:
                return 400, {"error": f"Invalid training parameters: {exc}"}

            if norm["model"] == "qwen4":
                if not Path(norm["gguf"]).exists():
                    return 400, {"error": f"Base GGUF model file not found: {norm['gguf']}"}
                if not norm["train_txt"]:
                    return 400, {"error": "Please specify the training dataset (--train-txt)."}
            if norm["train_txt"]:
                p_txt = Path(norm["train_txt"])
                if not p_txt.is_absolute():
                    p_txt = ROOT / p_txt
                if not p_txt.exists():
                    return 400, {"error": f"Training dataset file not found: {norm['train_txt']}"}
            if norm["eval_txt"]:
                p_ev = Path(norm["eval_txt"])
                if not p_ev.is_absolute():
                    p_ev = ROOT / p_ev
                if not p_ev.exists():
                    return 400, {"error": f"Validation dataset file not found: {norm['eval_txt']}"}

            out_dir.mkdir(parents=True, exist_ok=True)
            self._trn_logs.clear()
            self._trn_steps = []
            self._trn_evals = []
            self._trn_seen_steps = set()
            self._trn_start_info = None
            self._trn_final_info = None
            self._trn_done_info = None
            self._trn_last_error = ""
            self._trn_exit_code = None
            self._trn_config = norm
            self._trn_cmd = cmd
            self._trn_run_name = run_name
            self._trn_out_dir = str(out_dir)

            # Preload existing log.jsonl if resuming an existing run
            if (out_dir / "log.jsonl").exists():
                self._load_training_jsonl_locked(out_dir / "log.jsonl")

            self._trn_logs.append(f"[webui] Starting training: {' '.join(shlex.quote(c) for c in cmd)}")

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except Exception as exc:
                self._trn_status = "error"
                self._trn_last_error = str(exc)
                return 500, {"error": f"Failed to start train.py: {exc}"}

            self._trn_proc = proc
            self._trn_pid = proc.pid
            try:
                self._trn_pgid = os.getpgid(proc.pid)
            except OSError:
                self._trn_pgid = proc.pid
            self._trn_started_at = time.time()
            self._trn_status = "running"
            self._save_state_locked()

            t = threading.Thread(target=self._read_train_output, args=(proc,), name="train-stdout", daemon=True)
            t.start()

            return 200, {"ok": True, "pid": proc.pid, "run_name": run_name, "out_dir": str(out_dir), "cmd": cmd}

    def _read_train_output(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                txt = line.rstrip("\r\n")
                with self._lock:
                    self._ingest_train_line_locked(txt)
        except Exception:
            pass
        finally:
            rc = proc.wait()
            with self._lock:
                if self._trn_proc is proc:
                    self._trn_proc = None
                    self._trn_pid = None
                    self._trn_pgid = None
                    self._trn_exit_code = rc
                    if self._trn_status == "stopping":
                        self._trn_status = "stopped"
                    elif rc == 0:
                        self._trn_status = "done"
                    else:
                        self._trn_status = "error"
                        self._trn_last_error = f"train.py exited with code {rc}"
                    self._trn_logs.append(f"[webui] train.py finished (exit code {rc})")
                    self._save_state_locked()

    def stop_training(self, force: bool = False) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            proc = self._trn_proc
            pid = self._trn_pid
            pgid = self._trn_pgid
            if not proc and not pid:
                return 200, {"ok": True, "message": "Training is not running"}
            self._trn_status = "stopping"
            sig_name = "SIGKILL" if force else "SIGINT"
            self._trn_logs.append(f"[webui] Sending {sig_name} to train.py (PID {pid})...")

        if force:
            self._terminate_pid_group(proc, pid, pgid, first_sig=signal.SIGKILL, grace_s=2.0)
        else:
            # Send SIGINT cleanly for graceful exit; escalate only if stuck after grace period
            self._terminate_pid_group(proc, pid, pgid, first_sig=signal.SIGINT, grace_s=8.0)

        with self._lock:
            if self._trn_proc is proc:
                self._trn_proc = None
            self._trn_pid = None
            self._trn_pgid = None
            self._trn_status = "stopped"
            self._save_state_locked()

        return 200, {"ok": True, "message": f"Training stopped ({sig_name})"}

    def generate_train_script(self, cfg: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        try:
            cmd, norm, run_name, out_dir = self.build_train_cmd(cfg, default_vram_budget=self._default_vram_budget())
        except Exception as exc:
            return 400, {"error": f"Invalid parameters: {exc}"}

        out_dir.mkdir(parents=True, exist_ok=True)
        script_path = out_dir / "train.sh"
        # Use portable `python train.py ...` inside activated .venv
        cli_args = ["python", "train.py"] + cmd[3:]
        pretty = "python " + _format_shell_cmd(cli_args[1:])
        script = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n\n"
            f"# Generated by InsanelyBiased-Strata-Trainer WebUI on {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"# Run: {run_name}\n\n"
            f"cd {shlex.quote(str(ROOT))}\n"
            "if [[ -f .venv/bin/activate ]]; then\n"
            "  # shellcheck disable=SC1091\n"
            "  source .venv/bin/activate\n"
            "fi\n\n"
            f"exec {pretty} \"$@\"\n"
        )
        try:
            script_path.write_text(script, encoding="utf-8")
            script_path.chmod(0o755)
        except OSError as exc:
            return 500, {"error": f"Failed to write {script_path}: {exc}"}

        return 200, {
            "ok": True,
            "path": str(script_path),
            "rel_path": f"runs/{run_name}/train.sh",
            "script": script,
        }

    # ------------------------------------------------------------------
    # export_lora_gguf.py runner & CLI generator
    # ------------------------------------------------------------------
    @staticmethod
    def build_export_cmd(cfg: Dict[str, Any], portable: bool = False) -> Tuple[List[str], Dict[str, Any]]:
        adapter = str(cfg.get("adapter") or "").strip()
        base_gguf = str(cfg.get("base_gguf") or "").strip()
        out_path = str(cfg.get("out") or "").strip()
        outtype = str(cfg.get("outtype") or "f32").strip()
        alpha_raw = cfg.get("alpha")
        no_verify = bool(cfg.get("no_verify", False))

        if not adapter:
            raise ValueError("Please specify the .safetensors adapter path.")
        if not base_gguf:
            raise ValueError("Please specify the base GGUF model path (--base-gguf).")
        if not out_path:
            p_ad = Path(adapter)
            out_path = str(p_ad.parent / f"{p_ad.parent.name}-{p_ad.stem}.gguf")
        if outtype not in ("f32", "f16"):
            raise ValueError("outtype must be f32 or f16.")

        cmd = [
            "python" if portable else sys.executable,
            "export_lora_gguf.py" if portable else str(ROOT / "export_lora_gguf.py"),
            "--adapter",
            adapter,
            "--base-gguf",
            base_gguf,
            "--out",
            out_path,
            "--outtype",
            outtype,
        ]
        if not portable:
            cmd.insert(1, "-u")
        if alpha_raw not in (None, ""):
            cmd.extend(["--alpha", f"{float(alpha_raw):g}"])
        if no_verify:
            cmd.append("--no-verify")

        norm = {
            "adapter": adapter,
            "base_gguf": base_gguf,
            "out": out_path,
            "outtype": outtype,
            "alpha": None if alpha_raw in (None, "") else float(alpha_raw),
            "no_verify": no_verify,
        }
        return cmd, norm

    @staticmethod
    def build_compare_cli(adapter: str, base_gguf: str, scale: float = 1.0) -> str:
        cmd = [
            "python",
            "compare_lora.py",
            "--gguf",
            base_gguf,
            "--adapter",
            adapter,
            "--scale",
            f"{scale:g}",
        ]
        return " ".join(shlex.quote(c) for c in cmd)

    def start_export(self, cfg: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            if self._is_export_alive_locked():
                return 409, {"error": f"Export is already running (PID {self._exp_pid}). Please wait for it to finish."}
            try:
                cmd, norm = self.build_export_cmd(cfg, portable=False)
            except Exception as exc:
                return 400, {"error": f"Invalid export parameters: {exc}"}

            if not Path(norm["adapter"]).exists():
                return 400, {"error": f"Adapter file not found: {norm['adapter']}"}
            if not Path(norm["base_gguf"]).exists():
                return 400, {"error": f"Base GGUF model file not found: {norm['base_gguf']}"}

            self._exp_logs.clear()
            self._exp_delta_errors = []
            self._exp_output_size_mb = None
            self._exp_last_error = ""
            self._exp_exit_code = None
            self._exp_adapter = norm["adapter"]
            self._exp_base_gguf = norm["base_gguf"]
            self._exp_out_path = norm["out"]
            self._exp_cmd = cmd
            self._exp_logs.append(f"[webui] Export: {' '.join(shlex.quote(c) for c in cmd)}")

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except Exception as exc:
                self._exp_status = "error"
                self._exp_last_error = str(exc)
                return 500, {"error": f"Failed to start export_lora_gguf.py: {exc}"}

            self._exp_proc = proc
            self._exp_pid = proc.pid
            try:
                self._exp_pgid = os.getpgid(proc.pid)
            except OSError:
                self._exp_pgid = proc.pid
            self._exp_started_at = time.time()
            self._exp_status = "running"
            self._save_state_locked()

            t = threading.Thread(target=self._read_export_output, args=(proc,), name="export-stdout", daemon=True)
            t.start()

            return 200, {"ok": True, "pid": proc.pid, "out": norm["out"], "cmd": cmd}

    def _read_export_output(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                txt = line.rstrip("\r\n")
                m_delta = _DELTA_ERR_RE.match(txt)
                m_write = _WRITE_SIZE_RE.match(txt)
                with self._lock:
                    self._exp_logs.append(txt)
                    if m_delta:
                        self._exp_delta_errors.append(
                            {
                                "tensor": m_delta.group(1),
                                "gguf_rank": int(m_delta.group(2)),
                                "delta_err": float(m_delta.group(3)),
                                "delta_err_str": m_delta.group(3),
                                "full_mm_err": float(m_delta.group(4)) if m_delta.group(4) else None,
                                "full_mm_err_str": m_delta.group(4) or "",
                            }
                        )
                    if m_write:
                        self._exp_output_size_mb = float(m_write.group(2))
        except Exception:
            pass
        finally:
            rc = proc.wait()
            with self._lock:
                if self._exp_proc is proc:
                    self._exp_proc = None
                    self._exp_pid = None
                    self._exp_pgid = None
                    self._exp_exit_code = rc
                    if rc == 0:
                        self._exp_status = "done"
                    else:
                        self._exp_status = "error"
                        self._exp_last_error = f"export_lora_gguf.py exited with code {rc}"
                    self._exp_logs.append(f"[webui] Export finished (exit code {rc})")
                    self._save_state_locked()

    # ------------------------------------------------------------------
    # Unified status snapshot & shutdown cleanup
    # ------------------------------------------------------------------
    def status_snapshot(self, gpu_snap: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            srv_running = self._is_server_alive_locked()
            trn_running = self._is_training_alive_locked()
            exp_running = self._is_export_alive_locked()
            now = time.time()

            max_delta = (
                max((d["delta_err"] for d in self._exp_delta_errors), default=None)
                if self._exp_delta_errors
                else None
            )

            return {
                "gpu": gpu_snap,
                "server": {
                    "running": srv_running,
                    "status": self._srv_status,
                    "pid": self._srv_pid,
                    "port": int(self._srv_config.get("port") or 8080),
                    "config": dict(self._srv_config),
                    "started_at": self._srv_started_at,
                    "uptime_s": round(now - self._srv_started_at, 1) if srv_running and self._srv_started_at else 0.0,
                    "health_ok": self._srv_health_ok,
                    "last_error": self._srv_last_error,
                    "logs": list(self._srv_logs)[-150:],
                },
                "training": {
                    "running": trn_running,
                    "status": self._trn_status,
                    "pid": self._trn_pid,
                    "run_name": self._trn_run_name,
                    "out_dir": self._trn_out_dir,
                    "config": dict(self._trn_config),
                    "started_at": self._trn_started_at,
                    "uptime_s": round(now - self._trn_started_at, 1) if trn_running and self._trn_started_at else 0.0,
                    "exit_code": self._trn_exit_code,
                    "last_error": self._trn_last_error,
                    "metrics": {
                        "steps": list(self._trn_steps),
                        "evals": list(self._trn_evals),
                        "start": self._trn_start_info,
                        "final": self._trn_final_info,
                        "done": self._trn_done_info,
                    },
                    "logs": list(self._trn_logs)[-250:],
                },
                "export": {
                    "running": exp_running,
                    "status": self._exp_status,
                    "pid": self._exp_pid,
                    "adapter": self._exp_adapter,
                    "base_gguf": self._exp_base_gguf,
                    "out_path": self._exp_out_path,
                    "started_at": self._exp_started_at,
                    "exit_code": self._exp_exit_code,
                    "last_error": self._exp_last_error,
                    "output_size_mb": self._exp_output_size_mb,
                    "delta_errors": list(self._exp_delta_errors),
                    "max_delta_err": max_delta,
                    "logs": list(self._exp_logs)[-150:],
                },
                "ab_job": dict(self._ab_state),
            }

    def shutdown_all(self) -> None:
        """Guarantee every child process spawned by webui.py is terminated on exit."""
        self._stop_event.set()
        self._ab_cancel.set()

        with self._lock:
            srv_proc, srv_pid, srv_pgid = self._srv_proc, self._srv_pid, self._srv_pgid
            trn_proc, trn_pid, trn_pgid = self._trn_proc, self._trn_pid, self._trn_pgid
            exp_proc, exp_pid, exp_pgid = self._exp_proc, self._exp_pid, self._exp_pgid

        if trn_proc or trn_pid:
            print(f"[webui] Stopping train.py (PID {trn_pid})...", flush=True)
            self._terminate_pid_group(trn_proc, trn_pid, trn_pgid, first_sig=signal.SIGINT, grace_s=4.0)
        if srv_proc or srv_pid:
            print(f"[webui] Stopping llama-server (PID {srv_pid})...", flush=True)
            self._terminate_pid_group(srv_proc, srv_pid, srv_pgid, first_sig=signal.SIGTERM, grace_s=4.0)
        if exp_proc or exp_pid:
            print(f"[webui] Stopping export_lora_gguf.py (PID {exp_pid})...", flush=True)
            self._terminate_pid_group(exp_proc, exp_pid, exp_pgid, first_sig=signal.SIGTERM, grace_s=3.0)

        with self._lock:
            self._srv_proc = None
            self._srv_pid = None
            self._srv_pgid = None
            self._trn_proc = None
            self._trn_pid = None
            self._trn_pgid = None
            self._exp_proc = None
            self._exp_pid = None
            self._exp_pgid = None
            self._save_state_locked()


def _is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) != 0


class StrataHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: Tuple[str, int], handler_cls, gpu: GpuMonitor, pm: ProcessManager) -> None:
        self.gpu = gpu
        self.pm = pm
        super().__init__(server_address, handler_cls)


class StrataRequestHandler(http.server.BaseHTTPRequestHandler):
    server: StrataHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy polling logs; print only errors
        if args and len(args) >= 2 and str(args[1]).startswith(("4", "5")):
            sys.stderr.write(f"[http] {self.address_string()} - {format % args}\n")

    def _send_json(self, status: int, data: Any) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self._send_json(404, {"error": "Not found"})
            return
        mime, _ = mimetypes.guess_type(str(path))
        if not mime:
            mime = "application/octet-stream"
        if mime.startswith("text/") or mime in ("application/javascript", "application/json"):
            mime = f"{mime}; charset=utf-8"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return None, "Invalid Content-Length"
        if length == 0:
            return {}, None
        if length > 16 * 1024 * 1024:
            return None, "Payload too large"
        raw = self.rfile.read(length)
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            return None, f"Invalid JSON: {exc}"
        if not isinstance(obj, dict):
            return None, "JSON body must be an object"
        return obj, None

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            self._send_file(ASSETS_DIR / "index.html")
            return

        if path.startswith("/assets/"):
            rel = path[len("/assets/") :]
            target = (ASSETS_DIR / rel).resolve()
            if not str(target).startswith(str(ASSETS_DIR.resolve()) + os.sep):
                self._send_json(403, {"error": "Forbidden"})
                return
            self._send_file(target)
            return

        if path == "/api/status":
            snap = self.server.pm.status_snapshot(self.server.gpu.snapshot())
            self._send_json(200, snap)
            return

        if path == "/api/discover":
            base_ggufs = _find_base_ggufs()
            lora_ggufs = _find_lora_ggufs()
            datasets = _find_datasets()
            runs = _find_runs()
            default_gguf = base_ggufs[0]["path"] if base_ggufs else ""
            default_train = "data/train.txt" if (ROOT / "data" / "train.txt").exists() else (
                datasets[0]["path"] if datasets else ""
            )
            default_eval = "data/eval.txt" if (ROOT / "data" / "eval.txt").exists() else ""
            env_llama_bin = os.environ.get("LLAMA_SERVER_BIN", "").strip()
            default_llama_bin = _resolve_default_llama_server_bin()
            resolved_llama_bin = _resolve_executable(default_llama_bin) if default_llama_bin else None
            if resolved_llama_bin:
                llama_source = "env" if env_llama_bin else "path"
            else:
                llama_source = "env" if env_llama_bin else "none"
            gpu_snap = self.server.gpu.snapshot()
            gpu_total_gb = float(gpu_snap.get("total_gb") or 0.0)
            vram_budget_gb: Optional[float] = (
                max(1.0, int(gpu_total_gb * 0.8 * 2) / 2)
                if gpu_snap.get("ok") and gpu_total_gb > 0
                else None
            )
            self._send_json(
                200,
                {
                    "base_ggufs": base_ggufs,
                    "lora_ggufs": lora_ggufs,
                    "datasets": datasets,
                    "runs": runs,
                    "defaults": {
                        "llama_server_bin": resolved_llama_bin or default_llama_bin,
                        "llama_server_bin_exists": bool(resolved_llama_bin),
                        "llama_server_bin_source": llama_source,
                        "base_gguf": default_gguf,
                        "train_txt": default_train,
                        "eval_txt": default_eval,
                        "vram_budget_gb": vram_budget_gb,
                        "root": str(ROOT),
                    },
                },
            )
            return

        if path == "/api/checkpoints":
            self._send_json(200, {"checkpoints": _scan_checkpoints()})
            return

        if path == "/api/train/history":
            run_name = (qs.get("run") or [""])[0].strip()
            if not run_name or "/" in run_name or "\\" in run_name or ".." in run_name:
                self._send_json(400, {"error": "Invalid run name"})
                return
            log_path = RUNS_DIR / run_name / "log.jsonl"
            if not log_path.exists():
                self._send_json(404, {"error": f"Log file not found: {log_path}"})
                return
            data = _parse_log_jsonl(log_path)
            data["run_name"] = run_name
            data["has_state"] = (RUNS_DIR / run_name / "state.pt").exists()
            self._send_json(200, data)
            return

        self._send_json(404, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        body, err = self._read_json_body()
        if err is not None:
            self._send_json(400, {"error": err})
            return
        assert body is not None

        pm = self.server.pm

        if path == "/api/server/start":
            code, resp = pm.start_server(body)
            self._send_json(code, resp)
            return
        if path == "/api/server/stop":
            code, resp = pm.stop_server()
            self._send_json(code, resp)
            return
        if path == "/api/server/restart":
            code, resp = pm.restart_server(body)
            self._send_json(code, resp)
            return
        if path == "/api/server/generate-script":
            code, resp = pm.generate_server_script(body)
            self._send_json(code, resp)
            return
        if path == "/api/chat":
            code, resp = pm.chat_completion(body)
            self._send_json(code, resp)
            return
        if path == "/api/ab/run":
            code, resp = pm.start_auto_ab(body)
            self._send_json(code, resp)
            return
        if path == "/api/ab/cancel":
            code, resp = pm.cancel_auto_ab()
            self._send_json(code, resp)
            return

        if path == "/api/train/start":
            code, resp = pm.start_training(body)
            self._send_json(code, resp)
            return
        if path == "/api/train/stop":
            code, resp = pm.stop_training(force=bool(body.get("force", False)))
            self._send_json(code, resp)
            return
        if path == "/api/train/generate-script":
            code, resp = pm.generate_train_script(body)
            self._send_json(code, resp)
            return

        if path == "/api/export/start":
            code, resp = pm.start_export(body)
            self._send_json(code, resp)
            return
        if path == "/api/export/cli":
            try:
                cmd, norm = pm.build_export_cmd(body, portable=True)
                export_cli = " ".join(shlex.quote(c) for c in cmd)
                compare_cli = pm.build_compare_cli(
                    adapter=norm["adapter"],
                    base_gguf=norm["base_gguf"],
                    scale=float(body.get("compare_scale") or 1.0),
                )
                self._send_json(200, {"ok": True, "export_cli": export_cli, "compare_cli": compare_cli, "norm": norm})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        self._send_json(404, {"error": f"Unknown endpoint: {path}"})


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="InsanelyBiased-Strata-Trainer Local WebUI (stdlib only)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if not (ASSETS_DIR / "index.html").exists():
        sys.stderr.write(f"[webui] Error: file not found: {ASSETS_DIR / 'index.html'}\n")
        return 1

    gpu = GpuMonitor(interval_s=1.5)
    gpu.start()
    pm = ProcessManager(gpu=gpu)

    cleaned_up = False
    cleanup_lock = threading.Lock()

    def cleanup_once() -> None:
        nonlocal cleaned_up
        with cleanup_lock:
            if cleaned_up:
                return
            cleaned_up = True
        pm.shutdown_all()
        gpu.stop()

    atexit.register(cleanup_once)

    try:
        httpd = StrataHTTPServer((args.host, args.port), StrataRequestHandler, gpu=gpu, pm=pm)
    except OSError as exc:
        sys.stderr.write(f"[webui] Failed to bind {args.host}:{args.port}: {exc}\n")
        cleanup_once()
        return 1

    def _signal_handler(signum: int, _frame: Any) -> None:
        sig_name = signal.Signals(signum).name
        print(f"\n[webui] Received {sig_name}, shutting down child processes cleanly...", flush=True)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    print(f"[webui] InsanelyBiased-Strata-Trainer UI available at: http://{args.host}:{args.port}", flush=True)
    print(f"[webui] Working directory: {ROOT} | Ctrl+C to exit", flush=True)

    try:
        httpd.serve_forever(poll_interval=0.4)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        cleanup_once()
        print("[webui] Server stopped, all child processes terminated.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
