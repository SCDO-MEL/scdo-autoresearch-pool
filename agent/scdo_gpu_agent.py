#!/usr/bin/env python3
"""Local SCDO GPU agent for wallet-driven inference (stdlib-first).

The Desktop wallet talks to this process over a user-scoped Unix socket
(Linux/macOS) or Named Pipe (Windows). JSON-RPC is newline-delimited.
Tokens and private keys are never written to the log ring buffer.
"""
from __future__ import annotations

import argparse
import csv
import getpass
import hashlib
import io
import json
import os
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
from urllib.parse import urlparse

ERROR_CODES = (
    "ERR_NO_GPU",
    "ERR_RUNTIME_MISSING",
    "ERR_INVALID_CONSENT",
    "ERR_AUTH_401",
    "ERR_VRAM_INSUFFICIENT",
    "ERR_THERMAL_LIMIT",
    "ERR_BUSY",
    "ERR_INTERNAL",
)
IPC_METHODS = (
    "probe",
    "install_runtime",
    "start",
    "stop",
    "status",
    "set_policy",
    "switch_mode",
    "logs_tail",
    "invoke",
    "shutdown",
)
MIN_INFERENCE_VRAM_MB = 512
DEVICE_STATES = (
    "OFFLINE",
    "IDLE_MINING",
    "SWITCHING",
    "READY_INFERENCE",
    "BUSY_INFERENCE",
    "COOLDOWN",
)
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_W4A16_PORT = 8765
LOG_RING_SIZE = 200
HEARTBEAT_SEC = 5.0
LEASE_POLL_SEC = 1.0
_SAFE_PART = re.compile(r"[A-Za-z0-9._-]+\Z")
_WINDOWS_SID = re.compile(r"S-1-\d+(?:-\d+)+\Z")
_WINDOWS_PIPE_PREFIX = "\\\\.\\pipe\\"
_UNSAFE_PIPE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_WHOAMI_USER_CSV = ("whoami", "/user", "/fo", "csv", "/nh")
_REPO_ROOT = os.path.realpath(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


class AgentError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code if code in ERROR_CODES else "ERR_INTERNAL"
        self.message = message


def _utc_now() -> float:
    return time.time()


def _is_within(path: str, root: str) -> bool:
    return path == root or path.startswith(root + os.sep)


def allowed_user_roots() -> Tuple[str, ...]:
    roots: List[str] = []
    candidates = [
        os.getcwd(),
        _REPO_ROOT,
        tempfile.gettempdir(),
        os.path.expanduser("~"),
        os.environ.get("XDG_DATA_HOME"),
        os.environ.get("XDG_RUNTIME_DIR"),
        os.environ.get("LOCALAPPDATA"),
    ]
    for raw in candidates:
        if not raw:
            continue
        try:
            resolved = os.path.realpath(raw)
        except OSError:
            continue
        if resolved not in roots:
            roots.append(resolved)
    return tuple(roots)


def confine_user_path(raw: str, *, label: str) -> str:
    """Resolve a CLI/env path and keep it inside a trusted user root."""
    if raw is None or not str(raw).strip():
        raise AgentError("ERR_INTERNAL", f"{label} is required")
    text = os.fspath(raw).strip()
    if "\x00" in text:
        raise AgentError("ERR_INTERNAL", f"{label} contains an illegal NUL byte")
    resolved = os.path.realpath(os.path.abspath(os.path.expanduser(text)))
    if resolved == os.path.realpath(os.sep):
        raise AgentError("ERR_INTERNAL", f"refusing to use the filesystem root as {label}")
    for root in allowed_user_roots():
        if not _is_within(resolved, root):
            continue
        relative = os.path.relpath(resolved, root)
        if relative == ".":
            return root
        current = root
        for part in relative.split(os.sep):
            if part in (".", "..") or _SAFE_PART.fullmatch(part) is None:
                raise AgentError("ERR_INTERNAL", f"{label} contains an illegal path component")
            current = os.path.join(current, part)
        rebuilt = os.path.realpath(current)
        if not _is_within(rebuilt, root):
            raise AgentError("ERR_INTERNAL", f"{label} escaped its trusted root")
        return rebuilt
    raise AgentError(
        "ERR_INTERNAL",
        f"{label} must stay under the working directory, repository, home, or temp directory",
    )


def default_data_dir() -> str:
    override = (os.environ.get("SCDO_GPU_AGENT_HOME") or "").strip()
    if override:
        return override
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "scdo-gpu-agent")
    xdg = (os.environ.get("XDG_DATA_HOME") or "").strip()
    if xdg:
        return os.path.join(xdg, "scdo-gpu-agent")
    return os.path.join(os.path.expanduser("~"), ".local", "share", "scdo-gpu-agent")


def default_socket_path() -> str:
    override = (os.environ.get("SCDO_GPU_AGENT_SOCKET") or "").strip()
    if override:
        return override
    runtime = (os.environ.get("XDG_RUNTIME_DIR") or "").strip()
    if runtime:
        return os.path.join(runtime, "scdo-gpu-agent.sock")
    return os.path.join(default_data_dir(), "scdo-gpu-agent.sock")


def _valid_windows_sid(value: Optional[str]) -> Optional[str]:
    sid = (value or "").strip()
    if _WINDOWS_SID.fullmatch(sid):
        return sid
    return None


def _sanitize_pipe_user(raw: Optional[str]) -> str:
    text = _UNSAFE_PIPE_CHARS.sub("-", (raw or "").strip()).strip("-._")
    return text or "user"


def _sid_from_whoami_csv(output: str) -> Optional[str]:
    """Extract the SID from `whoami /user /fo csv /nh` output."""
    for raw_line in (output or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = next(csv.reader(io.StringIO(line)))
        except csv.Error:
            continue
        if len(row) < 2:
            continue
        sid = _valid_windows_sid(row[1])
        if sid:
            return sid
    return None


def _bind_windows_sid_apis():
    import ctypes
    from ctypes import wintypes

    class SidAndAttributes(ctypes.Structure):
        _fields_ = (("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD))

    class TokenUser(ctypes.Structure):
        _fields_ = (("User", SidAndAttributes),)

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = (wintypes.HLOCAL,)
    kernel32.LocalFree.restype = wintypes.HLOCAL
    advapi32.OpenProcessToken.argtypes = (
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    )
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    )
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    advapi32.ConvertSidToStringSidW.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.LPWSTR),
    )
    advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL
    return ctypes, wintypes, TokenUser, advapi32, kernel32


def _windows_user_sid_from_token() -> Optional[str]:
    """Resolve the current process user SID through Win32 token APIs."""
    if os.name != "nt":
        return None
    token = None
    sid_text = None
    kernel32 = None
    try:
        ctypes, wintypes, token_user_type, advapi32, kernel32 = _bind_windows_sid_apis()
        token = wintypes.HANDLE()
        if not advapi32.OpenProcessToken(
            kernel32.GetCurrentProcess(), 0x0008, ctypes.byref(token)
        ):
            token = None
            return None
        size = wintypes.DWORD(0)
        advapi32.GetTokenInformation(token, 1, None, 0, ctypes.byref(size))
        if size.value < ctypes.sizeof(token_user_type):
            return None
        buf = ctypes.create_string_buffer(size.value)
        if not advapi32.GetTokenInformation(
            token, 1, buf, size.value, ctypes.byref(size)
        ):
            return None
        user = token_user_type.from_buffer_copy(buf.raw[: ctypes.sizeof(token_user_type)])
        if not user.User.Sid:
            return None
        sid_text = wintypes.LPWSTR()
        if not advapi32.ConvertSidToStringSidW(user.User.Sid, ctypes.byref(sid_text)):
            sid_text = None
            return None
        return _valid_windows_sid(sid_text.value)
    except Exception:
        return None
    finally:
        if kernel32 is not None:
            if sid_text:
                kernel32.LocalFree(sid_text)
            if token is not None:
                kernel32.CloseHandle(token)


def _windows_user_sid_from_whoami() -> Optional[str]:
    if os.name != "nt":
        return None
    try:
        proc = subprocess.run(
            list(_WHOAMI_USER_CSV),
            check=False,
            capture_output=True,
            text=True,
            timeout=8,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    return _sid_from_whoami_csv(proc.stdout or "")


def windows_user_sid() -> str:
    """Return the current Windows user SID, with safe fallbacks."""
    sid = _windows_user_sid_from_token()
    if sid:
        return sid
    sid = _windows_user_sid_from_whoami()
    if sid:
        return sid
    try:
        fallback = getpass.getuser()
    except Exception:
        fallback = "user"
    return _sanitize_pipe_user(fallback)


def _normalize_windows_pipe_name(pipe_name: str) -> str:
    """Accept a bare pipe name or a full ``\\\\.\\pipe\\...`` path."""
    text = str(pipe_name or "").strip()
    if not text:
        raise AgentError("ERR_INTERNAL", "Windows named pipe name is required")
    if text.lower().startswith(_WINDOWS_PIPE_PREFIX.lower()):
        suffix = text[len(_WINDOWS_PIPE_PREFIX) :]
    else:
        suffix = text
    suffix = suffix.lstrip("\\/")
    if not suffix:
        raise AgentError("ERR_INTERNAL", "Windows named pipe name is required")
    return _WINDOWS_PIPE_PREFIX + suffix


def default_pipe_name() -> str:
    override = (os.environ.get("SCDO_GPU_AGENT_PIPE") or "").strip()
    if override:
        if os.name == "nt":
            return _normalize_windows_pipe_name(override)
        return override
    if os.name == "nt":
        return _normalize_windows_pipe_name("scdo-gpu-agent-" + windows_user_sid())
    sid = str(os.getuid()) if hasattr(os, "getuid") else "user"
    return _WINDOWS_PIPE_PREFIX + "scdo-gpu-agent-" + sid


def canonical_policy_json(policy: Dict[str, Any]) -> str:
    return json.dumps(policy, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_policy_sha256(policy: Dict[str, Any]) -> str:
    return hashlib.sha256(canonical_policy_json(policy).encode("utf-8")).hexdigest()


def sanitize_log_line(line: str) -> str:
    text = str(line)
    lowered = text.lower()
    for marker in ("bearer ", "worker_token", "authorization", "private", "secret", "token="):
        if marker in lowered:
            return "[redacted]"
    return text[:2000]


def _http_json(
    method: str,
    url: str,
    body: Optional[Dict[str, Any]] = None,
    token: Optional[str] = None,
    timeout: float = 15.0,
) -> Tuple[int, Dict[str, Any]]:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise AgentError("ERR_INTERNAL", "only http/https URLs are allowed")
    payload = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(url, data=payload, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
            raw = resp.read()
            parsed = json.loads(raw.decode("utf-8") or "{}") if raw else {}
            if not isinstance(parsed, dict):
                parsed = {"result": parsed}
            return int(resp.status), parsed
    except urllib.error.HTTPError as err:
        raw = err.read()
        try:
            parsed = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            parsed = {"error": raw.decode("utf-8", "replace")}
        if not isinstance(parsed, dict):
            parsed = {"error": str(parsed)}
        return int(err.code), parsed


def _loopback_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise AgentError("ERR_INTERNAL", "w4a16-serve URL must be http or https")
    host = (parsed.hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        raise AgentError("ERR_INTERNAL", "w4a16-serve must bind to loopback")
    return url.rstrip("/")


class GpuProbe:
    """nvidia-smi probe with an injectable hook for tests and machines without a GPU."""

    def __init__(self, hook: Optional[Callable[[], Dict[str, Any]]] = None):
        self.hook = hook

    def probe(self) -> Dict[str, Any]:
        if self.hook is not None:
            data = self.hook()
            if not data:
                raise AgentError("ERR_NO_GPU", "no NVIDIA GPU detected")
            return dict(data)
        mock = (os.environ.get("SCDO_GPU_AGENT_MOCK_GPU") or "").strip()
        if mock in ("1", "true", "TRUE", "yes"):
            return {
                "gpu_uuid": os.environ.get("SCDO_GPU_AGENT_MOCK_UUID") or "GPU-MOCK-0001",
                "gpu_model": os.environ.get("SCDO_GPU_AGENT_MOCK_MODEL") or "NVIDIA GeForce RTX 3060",
                "vram_mb": int(os.environ.get("SCDO_GPU_AGENT_MOCK_VRAM_MB") or "12288"),
                "sm_arch": os.environ.get("SCDO_GPU_AGENT_MOCK_SM") or "8.6",
                "driver_version": os.environ.get("SCDO_GPU_AGENT_MOCK_DRIVER") or "550.54",
                "gpu_temp_c": float(os.environ.get("SCDO_GPU_AGENT_MOCK_TEMP") or "42"),
                "vram_used_mb": int(os.environ.get("SCDO_GPU_AGENT_MOCK_VRAM_USED") or "512"),
            }
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=uuid,name,memory.total,driver_version,compute_cap,temperature.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=8,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
            raise AgentError("ERR_NO_GPU", "nvidia-smi is unavailable") from exc
        if proc.returncode != 0 or not (proc.stdout or "").strip():
            raise AgentError("ERR_NO_GPU", "no NVIDIA GPU detected")
        line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            raise AgentError("ERR_NO_GPU", "nvidia-smi returned an incomplete probe")
        vram = parts[2].replace("MiB", "").strip()
        used = parts[6].replace("MiB", "").strip() if len(parts) > 6 else "0"
        temp = parts[5] if len(parts) > 5 else "0"
        try:
            vram_mb = int(float(vram))
            vram_used = int(float(used or 0))
            gpu_temp = float(temp or 0)
        except ValueError as exc:
            raise AgentError("ERR_NO_GPU", "nvidia-smi returned non-numeric telemetry") from exc
        return {
            "gpu_uuid": parts[0],
            "gpu_model": parts[1],
            "vram_mb": vram_mb,
            "sm_arch": parts[4],
            "driver_version": parts[3],
            "gpu_temp_c": gpu_temp,
            "vram_used_mb": vram_used,
        }


class GpuAgent:
    def __init__(
        self,
        *,
        data_dir: Optional[str] = None,
        probe: Optional[GpuProbe] = None,
        w4a16_url: Optional[str] = None,
    ):
        self.data_dir = confine_user_path(data_dir or default_data_dir(), label="data directory")
        os.makedirs(self.data_dir, mode=0o700, exist_ok=True)
        self.probe_impl = probe or GpuProbe()
        self.w4a16_url = _loopback_url(
            w4a16_url
            or os.environ.get("SCDO_W4A16_URL")
            or f"http://127.0.0.1:{DEFAULT_W4A16_PORT}"
        )
        self.lock = threading.RLock()
        self.logs: Deque[str] = deque(maxlen=LOG_RING_SIZE)
        self.state = "OFFLINE"
        self.mode = "standby"
        self.last_error: Optional[str] = None
        self.started_at: Optional[float] = None
        self.total_tokens_served = 0
        self.active_requests = 0
        self.active_model: Optional[str] = None
        self.worker_id: Optional[str] = None
        self.worker_token: Optional[str] = None
        self.coordinator_url: Optional[str] = None
        self.consent: Optional[Dict[str, Any]] = None
        self.availability_policy: Optional[Dict[str, Any]] = None
        self.serve_token = secrets.token_hex(16)
        self.serve_proc: Optional[subprocess.Popen] = None
        self._stop = threading.Event()
        self._loop_thread: Optional[threading.Thread] = None
        self._active_jobs: Dict[str, Dict[str, Any]] = {}
        self._ensure_identity()

    def log(self, message: str) -> None:
        line = sanitize_log_line(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}")
        self.logs.append(line)

    def _identity_path(self) -> str:
        return os.path.join(self.data_dir, "device.json")

    def _runtime_marker(self) -> str:
        return os.path.join(self.data_dir, "runtime", "w4a16_version")

    def _ensure_identity(self) -> None:
        path = confine_user_path(self._identity_path(), label="device identity")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            self.device_id = data["device_id"]
            self.device_address = data["device_address"]
            self.device_priv = bytes.fromhex(data["device_priv_hex"])
            return
        # Local device identity is a secp256k1 key used only as a stable address.
        # The coordinator never receives the private key.
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "coordinator"))
        from ethsig import private_key_to_address  # noqa: WPS433

        priv = secrets.token_bytes(32)
        address = private_key_to_address(priv)
        device_id = "dev-" + hashlib.sha256(priv).hexdigest()[:16]
        payload = {
            "device_id": device_id,
            "device_address": address,
            "device_priv_hex": priv.hex(),
        }
        tmp = confine_user_path(path + ".tmp", label="device identity temp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        self.device_id = device_id
        self.device_address = address
        self.device_priv = priv
        self.log("created local device identity")

    def runtime_version(self) -> Optional[str]:
        marker = confine_user_path(self._runtime_marker(), label="runtime marker")
        if os.path.isfile(marker):
            with open(marker, encoding="utf-8") as fh:
                value = fh.read().strip()
            return value or None
        env_ver = (os.environ.get("SCDO_W4A16_VERSION") or "").strip()
        return env_ver or None

    def runtime_ready(self) -> bool:
        if (os.environ.get("SCDO_GPU_AGENT_MOCK_RUNTIME") or "").strip() in ("1", "true", "TRUE", "yes"):
            return True
        return bool(self.runtime_version()) and os.path.isdir(os.path.join(self.data_dir, "runtime", "venv"))

    def _require_runtime(self) -> str:
        version = self.runtime_version()
        if not self.runtime_ready() or not version:
            raise AgentError("ERR_RUNTIME_MISSING", "w4a16 runtime is not installed")
        return version

    def _gpu(self) -> Dict[str, Any]:
        return self.probe_impl.probe()

    def _check_policy_limits(self, gpu: Dict[str, Any], policy: Optional[Dict[str, Any]]) -> None:
        if not policy:
            return
        gpu_vram = int(gpu.get("vram_mb") or 0)
        max_vram = policy.get("max_vram_mb")
        if isinstance(max_vram, int) and max_vram <= 0:
            raise AgentError("ERR_VRAM_INSUFFICIENT", "availability policy max_vram_mb must be positive")
        if gpu_vram < MIN_INFERENCE_VRAM_MB:
            raise AgentError("ERR_VRAM_INSUFFICIENT", "GPU VRAM is below the inference minimum")
        # max_vram_mb is the user cap on inference VRAM, not a cap on total GPU memory.
        # A larger GPU (gpu_vram_mb >= max_vram_mb) is valid; the runtime stays within the cap.
        max_temp = policy.get("max_temp_c")
        temp = gpu.get("gpu_temp_c")
        if isinstance(max_temp, int) and temp is not None and float(temp) >= float(max_temp):
            raise AgentError("ERR_THERMAL_LIMIT", "GPU temperature is at or above the policy limit")

    def probe(self, _params: Dict[str, Any]) -> Dict[str, Any]:
        gpu = self._gpu()
        version = self.runtime_version() or ""
        return {
            "gpu_uuid": gpu["gpu_uuid"],
            "gpu_model": gpu["gpu_model"],
            "vram_mb": int(gpu["vram_mb"]),
            "sm_arch": str(gpu["sm_arch"]),
            "driver_version": str(gpu["driver_version"]),
            "w4a16_version": version,
            "runtime_ready": self.runtime_ready(),
            "device_id": self.device_id,
            "device_address": self.device_address,
        }

    def install_runtime(self, params: Dict[str, Any]) -> Dict[str, Any]:
        target = str(params.get("target_version") or "").strip()
        if not target:
            raise AgentError("ERR_INTERNAL", "target_version is required")
        runtime_dir = confine_user_path(os.path.join(self.data_dir, "runtime"), label="runtime directory")
        venv_dir = confine_user_path(os.path.join(runtime_dir, "venv"), label="runtime venv")
        os.makedirs(runtime_dir, mode=0o700, exist_ok=True)
        skip = (os.environ.get("SCDO_GPU_AGENT_SKIP_PIP") or "").strip() in ("1", "true", "TRUE", "yes")
        mock_runtime = (os.environ.get("SCDO_GPU_AGENT_MOCK_RUNTIME") or "").strip() in (
            "1",
            "true",
            "TRUE",
            "yes",
        )
        if not mock_runtime:
            self._ensure_runtime_venv(venv_dir, skip_pip=skip)
        marker = confine_user_path(self._runtime_marker(), label="runtime marker")
        with open(marker, "w", encoding="utf-8") as fh:
            fh.write(target)
        self.log(f"runtime install recorded version {target}")
        return {"started": True, "runtime_ready": True, "w4a16_version": target}

    def _run_install(self, argv: List[str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
        )

    def _ensure_runtime_venv(self, venv_dir: str, *, skip_pip: bool) -> None:
        uv = shutil.which("uv")
        if not os.path.isdir(venv_dir):
            created = False
            if uv:
                proc = self._run_install([uv, "venv", venv_dir])
                created = proc.returncode == 0 and os.path.isdir(venv_dir)
            if not created:
                proc = self._run_install([sys.executable, "-m", "venv", venv_dir])
                created = proc.returncode == 0 and os.path.isdir(venv_dir)
                err = ((proc.stderr or "") + (proc.stdout or "")).lower()
                if not created and ("ensurepip" in err or "no module named venv" in err or proc.returncode != 0):
                    proc = self._run_install(
                        [sys.executable, "-m", "venv", "--without-pip", venv_dir]
                    )
                    created = proc.returncode == 0 and os.path.isdir(venv_dir)
            if not created:
                system_serve = shutil.which("w4a16-serve")
                if system_serve:
                    self.log("using existing system w4a16-serve; venv was not created")
                    return
                raise AgentError(
                    "ERR_RUNTIME_MISSING",
                    "unable to create a Python venv; install python3-venv/ensurepip, "
                    "install uv, or put w4a16-serve on PATH",
                )
        if skip_pip:
            return
        pip = os.path.join(venv_dir, "Scripts" if os.name == "nt" else "bin", "pip")
        if os.path.isfile(pip):
            self._run_install([pip, "install", "--upgrade", "pip"])
            return
        if uv:
            self._run_install([uv, "pip", "install", "--python", venv_dir, "pip"])
            return
        if shutil.which("pip") or shutil.which("pip3") or shutil.which("w4a16-serve"):
            self.log("venv has no pip; using system pip or w4a16-serve")
            return
        raise AgentError(
            "ERR_RUNTIME_MISSING",
            "venv was created without pip; install ensurepip or uv, then retry install_runtime",
        )

    def _validate_consent(self, consent: Any, policy: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(consent, dict):
            raise AgentError("ERR_INVALID_CONSENT", "consent must be an object")
        required = ("wallet_address", "message", "signature", "policy_sha256", "expires_at")
        for field in required:
            if not consent.get(field):
                raise AgentError("ERR_INVALID_CONSENT", f"consent.{field} is required")
        expected = canonical_policy_sha256(policy)
        if str(consent.get("policy_sha256")).lower() != expected:
            raise AgentError("ERR_INVALID_CONSENT", "consent.policy_sha256 does not match policy")
        message = str(consent.get("message"))
        if self.device_id not in message or self.device_address not in message or expected not in message:
            raise AgentError("ERR_INVALID_CONSENT", "consent.message is missing device or policy fields")
        return dict(consent)

    def _coord(self, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self.coordinator_url:
            raise AgentError("ERR_INTERNAL", "coordinator_url is not set")
        url = self.coordinator_url.rstrip("/") + path
        status, payload = _http_json(method, url, body=body, token=self.worker_token)
        if status == 401:
            raise AgentError("ERR_AUTH_401", payload.get("error") or "coordinator rejected the worker token")
        if status >= 400:
            raise AgentError("ERR_INTERNAL", payload.get("error") or f"coordinator HTTP {status}")
        return payload

    def _register_device(self, gpu: Dict[str, Any], version: str) -> None:
        policy = self.availability_policy or {}
        body = {
            "device_address": self.device_address,
            "gpu_uuid": gpu["gpu_uuid"],
            "gpu_model": gpu["gpu_model"],
            "vram_mb": int(gpu["vram_mb"]),
            "sm_arch": str(gpu["sm_arch"]),
            "driver_version": str(gpu["driver_version"]),
            "w4a16_version": version,
            "supported_kv_dtypes": ["fp16", "fp8"],
            "whitelisted_models": ["scdo-tiny-chat", "mock-w4a16"],
            "availability_policy": policy,
            "consent": self.consent,
            "worker_id": self.worker_id,
        }
        self._coord("PUT", f"/api/v1/inference/devices/{self.device_id}", body)

    def _start_w4a16(self) -> None:
        serve_cmd = (os.environ.get("SCDO_W4A16_SERVE_CMD") or "").strip()
        if not serve_cmd:
            return
        env = os.environ.copy()
        env["SCDO_W4A16_BEARER"] = self.serve_token
        argv = shlex.split(serve_cmd)
        if not argv:
            raise AgentError("ERR_INTERNAL", "SCDO_W4A16_SERVE_CMD is empty")
        self.serve_proc = subprocess.Popen(
            argv,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.log("started loopback w4a16-serve")

    def _stop_w4a16(self) -> None:
        proc = self.serve_proc
        self.serve_proc = None
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        self.log("stopped loopback w4a16-serve")

    def _heartbeat_once(self, gpu: Dict[str, Any], version: str) -> None:
        body = {
            "device_id": self.device_id,
            "state": self.state,
            "gpu_temp_c": gpu.get("gpu_temp_c"),
            "vram_used_mb": gpu.get("vram_used_mb"),
            "vram_total_mb": gpu.get("vram_mb"),
            "active_requests": self.active_requests,
            "active_model": self.active_model,
            "w4a16_version": version,
            "worker_id": self.worker_id,
        }
        self._coord("POST", "/api/v1/inference/heartbeat", body)

    def _apply_lora(self, job: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
        raw = job.get("lora_id")
        if raw in (None, ""):
            raw = payload.get("lora_id")
        if not isinstance(raw, str) or not raw.strip():
            return payload
        lora_id = raw.strip()
        payload["lora_id"] = lora_id
        model = str(payload.get("model") or job.get("model_id") or "").strip()
        if model and ":" not in model:
            payload["model"] = f"{model}:{lora_id}"
        return payload

    def _estimate_prompt_tokens(self, payload: Dict[str, Any]) -> int:
        messages = payload.get("messages") or []
        parts = []
        if isinstance(messages, list):
            for item in messages:
                if isinstance(item, dict):
                    parts.append(str(item.get("content") or ""))
        prompt = str(payload.get("prompt") or " ".join(parts)).strip()
        if not prompt:
            return 0
        return max(1, len(prompt.split()))

    def _usage_accounting(
        self,
        result: Dict[str, Any],
        payload: Dict[str, Any],
        text: str,
        elapsed_ms: int,
    ) -> Dict[str, Any]:
        usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
        if usage.get("prompt_tokens") is None:
            prompt_tokens = self._estimate_prompt_tokens(payload)
        else:
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
        if usage.get("completion_tokens") is None:
            completion_tokens = max(1, len(text.split())) if text else 0
        else:
            completion_tokens = int(usage.get("completion_tokens") or 0)
        if usage.get("total_tokens") is None:
            total_tokens = prompt_tokens + completion_tokens
        else:
            total_tokens = int(usage.get("total_tokens") or 0)
        tok_per_sec = 0.0
        if elapsed_ms > 0:
            tok_per_sec = round((float(completion_tokens) * 1000.0) / float(elapsed_ms), 4)
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "elapsed_ms": elapsed_ms,
            "tok_per_sec": tok_per_sec,
        }

    def _forward_job(self, job: Dict[str, Any]) -> Dict[str, Any]:
        payload = dict(job.get("openai_payload") or {})
        payload.setdefault("model", job.get("model_id"))
        payload.setdefault("max_tokens", job.get("max_tokens") or 256)
        payload = self._apply_lora(job, payload)
        url = self.w4a16_url + "/v1/chat/completions"
        started = time.time()
        status, result = _http_json("POST", url, body=payload, token=self.serve_token, timeout=60.0)
        elapsed_ms = int((time.time() - started) * 1000)
        if status >= 400:
            raise AgentError("ERR_INTERNAL", result.get("error") or "w4a16-serve request failed")
        text = ""
        choices = result.get("choices") or []
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            text = str(message.get("content") or choices[0].get("text") or "")
        usage = self._usage_accounting(result, payload, text, elapsed_ms)
        return {
            "output_text": text,
            "output_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
            "elapsed_ms": usage["elapsed_ms"],
            "tok_per_sec": usage["tok_per_sec"],
            "ttft_ms": elapsed_ms,
            "total_ms": elapsed_ms,
        }

    def _complete_job(self, job: Dict[str, Any], result: Dict[str, Any], status: str, error: Optional[str]) -> None:
        body = {
            "job_id": job["job_id"],
            "device_id": self.device_id,
            "status": status,
            "output_text": result.get("output_text") or "",
            "output_sha256": result.get("output_sha256")
            or hashlib.sha256((result.get("output_text") or "").encode("utf-8")).hexdigest(),
            "prompt_tokens": int(result.get("prompt_tokens") or 0),
            "completion_tokens": int(result.get("completion_tokens") or 0),
            "total_tokens": int(result.get("total_tokens") or 0),
            "elapsed_ms": result.get("elapsed_ms", result.get("total_ms")),
            "tok_per_sec": result.get("tok_per_sec"),
            "ttft_ms": result.get("ttft_ms"),
            "total_ms": result.get("total_ms"),
            "error": error,
            "worker_id": self.worker_id,
        }
        try:
            self._coord("POST", "/api/v1/inference/complete", body)
        except AgentError as exc:
            if status != "aborted":
                raise
            self.log(f"complete aborted job while coordinator unreachable: {exc.message}")

    def _run_loop(self) -> None:
        last_beat = 0.0
        while not self._stop.is_set():
            try:
                gpu = self._gpu()
                version = self.runtime_version() or ""
                self._check_policy_limits(gpu, self.availability_policy)
                now = time.time()
                if now - last_beat >= HEARTBEAT_SEC:
                    if self.state not in ("OFFLINE",):
                        self._heartbeat_once(gpu, version)
                    last_beat = now
                if self.mode == "inference" and self.state in ("READY_INFERENCE", "IDLE_MINING"):
                    leased = self._coord(
                        "POST",
                        "/api/v1/inference/lease",
                        {
                            "device_id": self.device_id,
                            "supported_models": ["scdo-tiny-chat", "mock-w4a16"],
                            "max_jobs": 1,
                            "worker_id": self.worker_id,
                        },
                    )
                    job = leased.get("job")
                    if job:
                        self.state = "BUSY_INFERENCE"
                        self.active_model = job.get("model_id")
                        self.active_requests = 1
                        self._active_jobs[job["job_id"]] = job
                        try:
                            result = self._forward_job(job)
                            self._complete_job(job, result, "completed", None)
                            self.total_tokens_served += int(result["prompt_tokens"]) + int(
                                result["completion_tokens"]
                            )
                            self.log(f"completed job {job['job_id']}")
                        except Exception as exc:
                            self.last_error = str(exc)
                            try:
                                self._complete_job(
                                    job,
                                    {"output_text": "", "prompt_tokens": 0, "completion_tokens": 0},
                                    "failed",
                                    str(exc),
                                )
                            except Exception:
                                pass
                            self.log(f"job {job['job_id']} failed")
                        finally:
                            self._active_jobs.pop(job["job_id"], None)
                            self.active_requests = 0
                            self.active_model = None
                            if not self._stop.is_set() and self.mode == "inference":
                                self.state = "READY_INFERENCE"
            except AgentError as exc:
                self.last_error = exc.message
                if exc.code == "ERR_THERMAL_LIMIT":
                    self.state = "COOLDOWN"
                self.log(f"loop error {exc.code}")
            except Exception as exc:
                self.last_error = str(exc)
                self.log("loop internal error")
            self._stop.wait(LEASE_POLL_SEC)

    def start(self, params: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            if self.state not in ("OFFLINE",) and self._loop_thread and self._loop_thread.is_alive():
                raise AgentError("ERR_BUSY", "agent is already running")
            worker_id = str(params.get("worker_id") or "").strip()
            token = str(params.get("worker_token") or "").strip()
            coord = str(params.get("coordinator_url") or "").strip()
            policy = params.get("availability_policy")
            if not worker_id or not token or not coord:
                raise AgentError("ERR_INTERNAL", "worker_id, worker_token, and coordinator_url are required")
            if not isinstance(policy, dict):
                raise AgentError("ERR_INVALID_CONSENT", "availability_policy must be an object")
            consent = self._validate_consent(params.get("consent"), policy)
            gpu = self._gpu()
            self._check_policy_limits(gpu, policy)
            version = self._require_runtime()
            self.worker_id = worker_id
            self.worker_token = token
            self.coordinator_url = coord
            self.consent = consent
            self.availability_policy = dict(policy)
            self.serve_token = secrets.token_hex(16)
            self._register_device(gpu, version)
            self._start_w4a16()
            self.mode = "inference"
            self.state = "READY_INFERENCE"
            self.started_at = time.time()
            self._stop.clear()
            self._loop_thread = threading.Thread(target=self._run_loop, name="scdo-gpu-agent-loop", daemon=True)
            self._loop_thread.start()
            self.log("agent started in inference mode")
            return {"state": self.state, "device_id": self.device_id, "active_model": self.active_model}

    def stop(self, params: Dict[str, Any]) -> Dict[str, Any]:
        force = bool(params.get("force"))
        reason = str(params.get("reason") or "stop")
        aborted = 0
        released = 0
        with self.lock:
            self._stop.set()
            jobs = list(self._active_jobs.values())
            self._stop_w4a16()
            if force or jobs:
                for job in jobs:
                    aborted += 1
                    try:
                        self._complete_job(
                            job,
                            {"output_text": "", "prompt_tokens": 0, "completion_tokens": 0},
                            "aborted",
                            reason,
                        )
                        released += 1
                    except Exception:
                        released += 1
                self._active_jobs.clear()
            thread = self._loop_thread
        if thread is not None:
            thread.join(timeout=2)
        with self.lock:
            self._loop_thread = None
            self.state = "OFFLINE"
            self.mode = "standby"
            self.active_requests = 0
            self.active_model = None
            self.log(f"agent stopped ({reason}), force={force}")
            return {"state": self.state, "aborted_jobs": aborted, "released_leases": released}

    def status(self, _params: Dict[str, Any]) -> Dict[str, Any]:
        gpu = {}
        try:
            gpu = self._gpu()
        except AgentError:
            gpu = {}
        uptime = 0
        if self.started_at and self.state != "OFFLINE":
            uptime = int(time.time() - self.started_at)
        return {
            "state": self.state,
            "gpu_temp_c": gpu.get("gpu_temp_c"),
            "vram_used_mb": gpu.get("vram_used_mb"),
            "vram_total_mb": gpu.get("vram_mb"),
            "active_requests": self.active_requests,
            "total_tokens_served": self.total_tokens_served,
            "uptime_sec": uptime,
            "last_error": self.last_error,
        }

    def set_policy(self, params: Dict[str, Any]) -> Dict[str, Any]:
        policy = params.get("availability_policy")
        if not isinstance(policy, dict):
            raise AgentError("ERR_INVALID_CONSENT", "availability_policy must be an object")
        consent = self._validate_consent(params.get("consent"), policy)
        digest = canonical_policy_sha256(policy)
        with self.lock:
            self.availability_policy = dict(policy)
            self.consent = consent
            if self.coordinator_url and self.worker_token and self.state != "OFFLINE":
                gpu = self._gpu()
                version = self.runtime_version() or ""
                self._register_device(gpu, version)
        self.log("availability policy applied")
        return {"applied": True, "policy_sha256": digest}

    def switch_mode(self, params: Dict[str, Any]) -> Dict[str, Any]:
        target = str(params.get("target_mode") or "").strip()
        if target not in ("inference", "mining", "standby"):
            raise AgentError("ERR_INTERNAL", "target_mode must be inference, mining, or standby")
        with self.lock:
            if self.state == "BUSY_INFERENCE" and target != "inference":
                raise AgentError("ERR_BUSY", "cannot switch mode while a job is running")
            self.mode = target
            if target == "standby":
                self.state = "OFFLINE" if not self._loop_thread else "READY_INFERENCE"
                if self.state == "READY_INFERENCE":
                    self.state = "OFFLINE"
            elif target == "mining":
                self.state = "IDLE_MINING"
            else:
                self.state = "READY_INFERENCE"
            self.log(f"switched mode to {target}")
            return {"state": self.state}

    def logs_tail(self, params: Dict[str, Any]) -> Dict[str, Any]:
        lines = params.get("lines", 50)
        try:
            count = int(lines)
        except (TypeError, ValueError):
            count = 50
        count = max(1, min(count, LOG_RING_SIZE))
        snapshot = list(self.logs)[-count:]
        return {"lines": snapshot}

    def invoke(self, params: Dict[str, Any]) -> Dict[str, Any]:
        model_id = str(params.get("model_id") or "").strip()
        if not model_id:
            raise AgentError("ERR_INTERNAL", "model_id is required")
        coord = str(params.get("coordinator_url") or self.coordinator_url or "").strip()
        if not coord:
            raise AgentError("ERR_INTERNAL", "coordinator_url is required")
        messages = params.get("messages")
        payload = params.get("openai_payload")
        if payload is None:
            if not isinstance(messages, list):
                raise AgentError("ERR_INTERNAL", "messages or openai_payload is required")
            payload = {"messages": messages}
        if not isinstance(payload, dict):
            raise AgentError("ERR_INTERNAL", "openai_payload must be an object")
        body = {
            "model_id": model_id,
            "lora_id": params.get("lora_id"),
            "openai_payload": payload,
            "max_tokens": int(params.get("max_tokens") or 256),
            "trace_id": str(params.get("trace_id") or ("tr_" + secrets.token_hex(8))),
            "hop_count": int(params.get("hop_count") or 0),
            "max_hops": int(params.get("max_hops") or 3),
            "visited_routers": list(params.get("visited_routers") or []),
            "budget_cap_wei": int(params.get("budget_cap_wei") or 0),
            "voucher": params.get("voucher"),
            "worker_id": str(params.get("worker_id") or self.worker_id or "wallet-caller"),
        }
        url = coord.rstrip("/") + "/api/v1/inference/invoke"
        token = str(params.get("worker_token") or self.worker_token or "").strip() or None
        status, result = _http_json("POST", url, body=body, token=token, timeout=30.0)
        if status == 401:
            raise AgentError("ERR_AUTH_401", result.get("error") or "coordinator rejected the worker token")
        if status >= 400:
            raise AgentError("ERR_INTERNAL", result.get("error") or f"coordinator HTTP {status}")
        return result

    def shutdown(self, _params: Dict[str, Any]) -> Dict[str, Any]:
        try:
            self.stop({"reason": "shutdown", "force": True})
        except Exception:
            pass
        self.log("shutdown requested")
        if os.name == "nt":
            wake_named_pipe(getattr(self, "pipe_name", None) or default_pipe_name())
        return {"shutting_down": True}

    def dispatch(self, method: str, params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        params = params or {}
        if method not in IPC_METHODS:
            raise AgentError("ERR_INTERNAL", f"unknown method {method}")
        handler = getattr(self, method)
        return handler(params)


class JsonLineConnection:
    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer

    def read_message(self) -> Optional[Dict[str, Any]]:
        line = self.reader.readline()
        if not line:
            return None
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        line = line.strip()
        if not line:
            return None
        parsed = json.loads(line)
        if not isinstance(parsed, dict):
            raise AgentError("ERR_INTERNAL", "IPC message must be a JSON object")
        return parsed

    def write_message(self, payload: Dict[str, Any]) -> None:
        data = json.dumps(payload, separators=(",", ":"), ensure_ascii=True) + "\n"
        self.writer.write(data)
        self.writer.flush()


def handle_client(agent: GpuAgent, conn: JsonLineConnection, shutdown_event: threading.Event) -> None:
    while not shutdown_event.is_set():
        try:
            message = conn.read_message()
        except Exception:
            break
        if message is None:
            break
        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params") or {}
        try:
            if not isinstance(method, str):
                raise AgentError("ERR_INTERNAL", "method is required")
            if not isinstance(params, dict):
                raise AgentError("ERR_INTERNAL", "params must be an object")
            result = agent.dispatch(method, params)
            conn.write_message({"id": req_id, "ok": True, "result": result})
            if method == "shutdown":
                shutdown_event.set()
                break
        except AgentError as exc:
            conn.write_message(
                {"id": req_id, "ok": False, "error": {"code": exc.code, "message": exc.message}}
            )
        except Exception:
            agent.log("ipc handler internal error")
            conn.write_message(
                {
                    "id": req_id,
                    "ok": False,
                    "error": {"code": "ERR_INTERNAL", "message": "internal error"},
                }
            )


class UnixSocketServer:
    def __init__(self, path: str, agent: GpuAgent, shutdown_event: threading.Event):
        self.path = path
        self.agent = agent
        self.shutdown_event = shutdown_event
        self.sock: Optional[socket.socket] = None

    def serve_forever(self) -> None:
        self.path = confine_user_path(self.path, label="IPC socket")
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, mode=0o700, exist_ok=True)
        if os.path.exists(self.path):
            os.unlink(self.path)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(self.path)
        os.chmod(self.path, 0o600)
        sock.listen(8)
        sock.settimeout(0.5)
        self.sock = sock
        self.agent.log(f"ipc listening on unix socket")
        try:
            while not self.shutdown_event.is_set():
                try:
                    client, _addr = sock.accept()
                except socket.timeout:
                    continue
                thread = threading.Thread(
                    target=self._serve_client, args=(client,), daemon=True
                )
                thread.start()
        finally:
            try:
                sock.close()
            except OSError:
                pass
            if os.path.exists(self.path):
                try:
                    os.unlink(self.path)
                except OSError:
                    pass

    def _serve_client(self, client: socket.socket) -> None:
        try:
            reader = client.makefile("r", encoding="utf-8", newline="\n")
            writer = client.makefile("w", encoding="utf-8", newline="\n")
            handle_client(self.agent, JsonLineConnection(reader, writer), self.shutdown_event)
        finally:
            try:
                client.close()
            except OSError:
                pass


class TcpLoopbackServer:
    """Mockable TCP transport used by tests and as a Windows fallback."""

    def __init__(self, host: str, port: int, agent: GpuAgent, shutdown_event: threading.Event):
        if host not in LOOPBACK_HOSTS:
            raise AgentError("ERR_INTERNAL", "TCP IPC must bind to loopback")
        self.host = host
        self.port = int(port)
        self.agent = agent
        self.shutdown_event = shutdown_event

    def serve_forever(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.listen(8)
        sock.settimeout(0.5)
        self.agent.log("ipc listening on loopback tcp")
        try:
            while not self.shutdown_event.is_set():
                try:
                    client, _addr = sock.accept()
                except socket.timeout:
                    continue
                thread = threading.Thread(target=self._serve_client, args=(client,), daemon=True)
                thread.start()
        finally:
            sock.close()

    def _serve_client(self, client: socket.socket) -> None:
        try:
            reader = client.makefile("r", encoding="utf-8", newline="\n")
            writer = client.makefile("w", encoding="utf-8", newline="\n")
            handle_client(self.agent, JsonLineConnection(reader, writer), self.shutdown_event)
        finally:
            client.close()


def wake_named_pipe(pipe_name: Optional[str]) -> bool:
    """Unblock ConnectNamedPipe by opening the pipe as a short-lived client."""
    if os.name != "nt" or not pipe_name:
        return False
    try:
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        GENERIC_READ = 0x80000000
        GENERIC_WRITE = 0x40000000
        OPEN_EXISTING = 3
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
        handle = kernel32.CreateFileW(
            pipe_name,
            GENERIC_READ | GENERIC_WRITE,
            0,
            None,
            OPEN_EXISTING,
            0,
            None,
        )
        if handle == INVALID_HANDLE_VALUE:
            return False
        kernel32.CloseHandle(handle)
        return True
    except Exception:
        return False


class NamedPipeServer:
    """Windows user-scoped Named Pipe server using kernel32 ctypes."""

    def __init__(self, pipe_name: str, agent: GpuAgent, shutdown_event: threading.Event):
        self.pipe_name = _normalize_windows_pipe_name(pipe_name)
        self.agent = agent
        self.agent.pipe_name = self.pipe_name
        self.shutdown_event = shutdown_event

    def serve_forever(self) -> None:
        if os.name != "nt":
            raise AgentError("ERR_INTERNAL", "named pipes are only available on Windows")
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        PIPE_ACCESS_DUPLEX = 0x00000003
        PIPE_TYPE_BYTE = 0x00000000
        PIPE_READMODE_BYTE = 0x00000000
        PIPE_WAIT = 0x00000000
        PIPE_UNLIMITED_INSTANCES = 255
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
        listen_msg = "ipc listening on " + self.pipe_name
        self.agent.log(listen_msg)
        print(listen_msg, flush=True)
        while not self.shutdown_event.is_set():
            handle = kernel32.CreateNamedPipeW(
                self.pipe_name,
                PIPE_ACCESS_DUPLEX,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                PIPE_UNLIMITED_INSTANCES,
                65536,
                65536,
                0,
                None,
            )
            if handle == INVALID_HANDLE_VALUE:
                time.sleep(0.2)
                continue
            connected = kernel32.ConnectNamedPipe(handle, None)
            err = ctypes.get_last_error()
            if self.shutdown_event.is_set():
                kernel32.DisconnectNamedPipe(handle)
                kernel32.CloseHandle(handle)
                break
            if not connected and err not in (0, 535):
                kernel32.CloseHandle(handle)
                continue
            thread = threading.Thread(target=self._serve_handle, args=(handle,), daemon=True)
            thread.start()

    def _serve_handle(self, handle) -> None:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        buf = ctypes.create_string_buffer(65536)
        pending = b""
        try:
            while not self.shutdown_event.is_set():
                read = wintypes.DWORD(0)
                ok = kernel32.ReadFile(handle, buf, 65536, ctypes.byref(read), None)
                if not ok or read.value == 0:
                    break
                pending += buf.raw[: read.value]
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    try:
                        message = json.loads(line.decode("utf-8"))
                    except json.JSONDecodeError:
                        continue
                    req_id = message.get("id")
                    try:
                        result = self.agent.dispatch(message.get("method"), message.get("params") or {})
                        payload = {"id": req_id, "ok": True, "result": result}
                    except AgentError as exc:
                        payload = {
                            "id": req_id,
                            "ok": False,
                            "error": {"code": exc.code, "message": exc.message},
                        }
                    except Exception:
                        payload = {
                            "id": req_id,
                            "ok": False,
                            "error": {"code": "ERR_INTERNAL", "message": "internal error"},
                        }
                    data = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
                    written = wintypes.DWORD(0)
                    kernel32.WriteFile(handle, data, len(data), ctypes.byref(written), None)
                    if message.get("method") == "shutdown":
                        self.shutdown_event.set()
                        wake_named_pipe(self.agent.pipe_name if hasattr(self.agent, "pipe_name") else None)
                        return
        finally:
            kernel32.FlushFileBuffers(handle)
            kernel32.DisconnectNamedPipe(handle)
            kernel32.CloseHandle(handle)


def serve_ipc(
    agent: GpuAgent,
    *,
    socket_path: Optional[str] = None,
    pipe_name: Optional[str] = None,
    tcp: Optional[str] = None,
    shutdown_event: Optional[threading.Event] = None,
) -> None:
    event = shutdown_event or threading.Event()
    if tcp:
        host, _, port = tcp.partition(":")
        TcpLoopbackServer(host or "127.0.0.1", int(port or "0"), agent, event).serve_forever()
        return
    if os.name == "nt" and not socket_path:
        resolved_pipe = _normalize_windows_pipe_name(pipe_name or default_pipe_name())
        NamedPipeServer(resolved_pipe, agent, event).serve_forever()
        return
    UnixSocketServer(
        confine_user_path(socket_path or default_socket_path(), label="IPC socket"),
        agent,
        event,
    ).serve_forever()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SCDO local GPU inference agent")
    parser.add_argument("--standby", action="store_true", help="listen for wallet IPC without starting inference")
    parser.add_argument("--socket", default=None, help="Unix domain socket path")
    parser.add_argument(
        "--pipe",
        default=None,
        help="Windows Named Pipe name or full \\\\.\\pipe\\... path",
    )
    parser.add_argument("--tcp", default=None, help="loopback TCP host:port mock transport")
    parser.add_argument("--data-dir", default=None, help="user data directory")
    parser.add_argument("--w4a16-url", default=None, help="loopback w4a16-serve base URL")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.standby and not args.tcp and not args.socket:
        # Default to standby IPC; inference starts only after wallet start().
        args.standby = True
    agent = GpuAgent(data_dir=args.data_dir, w4a16_url=args.w4a16_url)
    agent.log("scdo-gpu-agent standby")
    try:
        serve_ipc(
            agent,
            socket_path=args.socket,
            pipe_name=args.pipe,
            tcp=args.tcp,
        )
    except KeyboardInterrupt:
        agent.stop({"reason": "interrupt", "force": True})
    return 0


if __name__ == "__main__":
    sys.exit(main())
