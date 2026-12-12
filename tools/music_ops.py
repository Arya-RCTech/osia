"""
music_ops.py — Local music playback (VLC GUI TCP RC + MPRIS playerctl fallback)
and SQLite FTS5 music library index for OSIA.

Zero mandatory third-party pip dependencies beyond OSIA's core stdlib + Pydantic:
- VLC is auto-discovered from PATH / OS install locations and auto-launched in
  GUI mode with TCP RC (`oldrc` on Linux/macOS, `rc` on Windows) on first play.
- Audio tags use `tinytag` if installed, otherwise OSIA's zero-dependency
  `metadata_ops._extract_single_file_metadata` (mutagen / native binary / ffprobe).
- Optional Linux global media fallback via `playerctl` controls browser/Spotify
  MPRIS audio without spawning VLC.
"""

from __future__ import annotations

import os
import re
import sys
import time
import shutil
import socket
import sqlite3
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
from urllib.parse import unquote
from pydantic import BaseModel, Field

try:
    from tools.fs_common import NOISY_DIRS
except ImportError:
    try:
        from fs_common import NOISY_DIRS  # type: ignore[import-not-found]
    except ImportError:
        NOISY_DIRS = {
            ".git", "node_modules", "__pycache__", ".venv", "venv",
            ".dart_tool", "build", ".idea", ".vscode",
        }

try:
    from tools.metadata_ops import _extract_single_file_metadata
except ImportError:
    try:
        from metadata_ops import _extract_single_file_metadata  # type: ignore[import-not-found]
    except ImportError:
        _extract_single_file_metadata = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------

VLC_RC_HOST = os.environ.get("OSIA_VLC_HOST", "127.0.0.1")
VLC_RC_PORT = int(os.environ.get("OSIA_VLC_PORT", "50000"))

AUDIO_EXTS = frozenset({
    ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus",
    ".wav", ".wma", ".alac", ".aiff", ".webm",
})
PLAYLIST_EXTS = frozenset({".m3u", ".m3u8", ".pls", ".xspf"})

_FILLER_WORDS = frozenset({
    "my", "the", "a", "an", "some", "any", "good", "nice", "random",
    "please", "vibe", "vibes", "mood", "stuff", "tunes", "hits", "bangers",
    "folder", "directory", "dir", "playlist", "music", "songs", "song",
    "tracks", "track", "album",
})

_MOOD_GENRE_EXPANSIONS: Dict[str, List[str]] = {
    "pop": ["pop", "indie", "synth", "bollywood", "dance"],
    "chill": ["chill", "acoustic", "indie", "lofi", "soft", "soul", "ballad", "ambient"],
    "relax": ["chill", "acoustic", "indie", "lofi", "soft", "ambient", "classical"],
    "calm": ["chill", "acoustic", "soft", "ambient", "classical", "instrumental"],
    "sad": ["sad", "melancholy", "ballad", "acoustic", "indie", "soul"],
    "upbeat": ["pop", "rock", "dance", "edm", "electronic", "hip", "funk"],
    "party": ["pop", "dance", "edm", "electronic", "bollywood", "hip", "rap"],
    "workout": ["rock", "metal", "edm", "electronic", "hip", "rap", "pop"],
    "rock": ["rock", "alternative", "alt", "metal", "grunge", "indie"],
    "indie": ["indie", "alternative", "acoustic", "folk", "pop"],
    "bollywood": ["bollywood", "hindi", "desi", "indian", "filmi"],
    "hindi": ["hindi", "bollywood", "desi", "indian"],
    "bengali": ["bengali", "bangla", "kolkata"],
    "bangla": ["bangla", "bengali", "kolkata"],
    "hiphop": ["hip", "hop", "rap", "trap"],
    "rap": ["rap", "hip", "hop", "trap"],
    "lofi": ["lofi", "lo", "fi", "chill", "ambient", "instrumental"],
    "classical": ["classical", "instrumental", "orchestra", "piano", "sitar"],
    "instrumental": ["instrumental", "classical", "acoustic", "piano", "ambient"],
}


# ---------------------------------------------------------------------------
# 1. VLC Auto-Discovery, Launch & TCP RC Client
# ---------------------------------------------------------------------------

def find_vlc_executable() -> Optional[str]:
    """Locate the system VLC binary without requiring it inside any venv."""
    env_path = os.environ.get("OSIA_VLC_PATH", "").strip()
    if env_path and os.path.isfile(env_path):
        return env_path

    which_vlc = shutil.which("vlc")
    if which_vlc:
        return which_vlc

    if sys.platform == "win32":
        candidates = [
            r"C:\Program Files\VideoLAN\VLC\vlc.exe",
            r"C:\Program Files (x86)\VideoLAN\VLC\vlc.exe",
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\VideoLAN\VLC\vlc.exe"),
        ]
    elif sys.platform == "darwin":
        candidates = [
            "/Applications/VLC.app/Contents/MacOS/VLC",
            os.path.expanduser("~/Applications/VLC.app/Contents/MacOS/VLC"),
        ]
    else:
        candidates = [
            "/usr/bin/vlc",
            "/usr/local/bin/vlc",
            "/snap/bin/vlc",
            "/var/lib/flatpak/exports/bin/org.videolan.VLC",
        ]

    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return None


def build_vlc_launch_cmd(
    vlc_bin: str,
    host: str = VLC_RC_HOST,
    port: int = VLC_RC_PORT,
    platform: Optional[str] = None,
) -> List[str]:
    """Build GUI-mode VLC launch args with TCP Remote Control enabled."""
    plat = platform or sys.platform
    if plat == "win32":
        return [vlc_bin, "--extraintf", "rc", f"--rc-host={host}:{port}"]
    return [vlc_bin, "--extraintf", "oldrc", "--rc-fake-tty", f"--rc-host={host}:{port}"]


def _path_to_vlc_uri(path: str) -> str:
    """Convert a local filesystem path to a file:// URI safe for VLC RC."""
    p = Path(os.path.expanduser(path)).resolve()
    return p.as_uri()


def _clean_rc_output(raw: str) -> str:
    """Strip VLC RC prompts ('> ') and normalize line endings."""
    lines = []
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        stripped = line
        while stripped.startswith("> "):
            stripped = stripped[2:]
        if stripped == ">":
            stripped = ""
        if stripped.strip():
            lines.append(stripped.strip())
    return "\n".join(lines)


class VLCClient:
    """Thread-safe TCP RC client for a single persistent GUI VLC instance."""

    def __init__(self, host: str = VLC_RC_HOST, port: int = VLC_RC_PORT) -> None:
        self.host = host
        self.port = port
        self._lock = threading.RLock()

    def is_running(self) -> bool:
        """Return True if VLC RC TCP port is accepting connections."""
        try:
            with socket.create_connection((self.host, self.port), timeout=0.35):
                return True
        except OSError:
            return False

    def ensure_running(self, timeout_sec: float = 6.0) -> Tuple[bool, Optional[str]]:
        """Ensure GUI VLC is running with RC TCP listening; spawn if needed."""
        with self._lock:
            if self.is_running():
                return True, None

            vlc_bin = find_vlc_executable()
            if not vlc_bin:
                return (
                    False,
                    "VLC executable not found. Install VLC or set OSIA_VLC_PATH.",
                )

            cmd = build_vlc_launch_cmd(vlc_bin, self.host, self.port)
            popen_kwargs: Dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if sys.platform == "win32":
                detached = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
                new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
                popen_kwargs["creationflags"] = detached | new_group
            else:
                popen_kwargs["start_new_session"] = True

            try:
                subprocess.Popen(cmd, **popen_kwargs)
            except Exception as exc:
                return False, f"Failed to launch VLC ({vlc_bin}): {exc}"

            deadline = time.monotonic() + timeout_sec
            while time.monotonic() < deadline:
                if self.is_running():
                    return True, None
                time.sleep(0.15)

            return (
                False,
                f"Timed out waiting for VLC RC on {self.host}:{self.port}.",
            )

    def _recv_until_quiet(self, sock: socket.socket, timeout: float) -> str:
        sock.settimeout(timeout)
        chunks: List[bytes] = []
        while True:
            try:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
                if data.endswith(b"> ") or data.endswith(b"\n> "):
                    break
            except socket.timeout:
                break
            except OSError:
                break
        return b"".join(chunks).decode("utf-8", errors="replace")

    def send_command(self, cmd: str, read_timeout: float = 0.25) -> str:
        """Send a single RC command and return cleaned response text."""
        results = self.send_commands([cmd], read_timeout=read_timeout)
        return results[0] if results else ""

    def send_commands(self, cmds: List[str], read_timeout: float = 0.25) -> List[str]:
        """Send multiple RC commands over one TCP connection."""
        if not cmds:
            return []
        outputs: List[str] = []
        with self._lock:
            with socket.create_connection((self.host, self.port), timeout=2.0) as sock:
                # Drain initial VLC welcome banner if present
                self._recv_until_quiet(sock, timeout=0.08)
                for cmd in cmds:
                    payload = (cmd.strip() + "\n").encode("utf-8")
                    sock.sendall(payload)
                    raw = self._recv_until_quiet(sock, timeout=read_timeout)
                    outputs.append(_clean_rc_output(raw))
        return outputs

    def get_status(self) -> Dict[str, Any]:
        """Query VLC state, title, volume, position, and duration."""
        if not self.is_running():
            return {"running": False, "state": "stopped"}

        try:
            res = self.send_commands(["status", "is_playing", "get_title", "get_time", "get_length"])
        except OSError as exc:
            return {"running": False, "state": "stopped", "error": str(exc)}

        status_raw = res[0] if len(res) > 0 else ""
        is_playing_raw = res[1].strip() if len(res) > 1 else ""
        title_raw = res[2] if len(res) > 2 else ""
        time_raw = res[3] if len(res) > 3 else ""
        len_raw = res[4] if len(res) > 4 else ""

        state = "stopped"
        if re.search(r"type\s+['\"]?pause['\"]?\s+to\s+continue", status_raw, re.I):
            state = "paused"
        elif re.search(r"\bstate\s+playing\b", status_raw, re.I):
            state = "playing"
        elif re.search(r"\bstate\s+paused\b", status_raw, re.I):
            state = "paused"
        elif re.search(r"\bstate\s+stopped\b", status_raw, re.I):
            state = "stopped"
        elif re.search(r"\bpause\s+state:\s*\d+\b", status_raw, re.I):
            state = "paused"
        else:
            # VLC oldrc / Windows rc emits numeric VLC input_state_e:
            # 1=opening, 2=buffering, 3=playing, 4=paused, 0/5=stopped/ended
            m_num = re.search(r"\bplay\s+state:\s*(\d+)\b", status_raw, re.I)
            if m_num:
                code = int(m_num.group(1))
                if code in (1, 2, 3):
                    state = "playing"
                elif code == 4:
                    state = "paused"
                else:
                    state = "stopped"

        if state == "stopped" and re.search(r"(?:^|\s)1(?:\s|$)", is_playing_raw):
            state = "playing"

        input_path: Optional[str] = None
        m_input = re.search(r"new\s+input:\s*(.+)", status_raw, re.I)
        if m_input:
            raw_uri = m_input.group(1).strip().rstrip(")").strip()
            if raw_uri.startswith("file://"):
                decoded = unquote(raw_uri[7:]).strip()
                if sys.platform == "win32" and re.match(r"^/[A-Za-z]:/", decoded):
                    decoded = decoded[1:]
                input_path = decoded
            else:
                input_path = raw_uri

        volume_pct: Optional[int] = None
        m_vol = re.search(r"audio\s+volume:\s*(\d+)", status_raw, re.I)
        if m_vol:
            vlc_vol = int(m_vol.group(1))
            volume_pct = max(0, min(100, round(vlc_vol * 100 / 256)))

        def _parse_int(s: str) -> Optional[int]:
            m = re.search(r"(-?\d+)", s or "")
            if not m:
                return None
            val = int(m.group(1))
            return val if val >= 0 else None

        title = title_raw.strip() if title_raw.strip() else None
        if not title and input_path:
            title = Path(input_path).stem

        return {
            "running": True,
            "player": "vlc",
            "state": state,
            "title": title,
            "path": input_path,
            "volume_pct": volume_pct,
            "position_sec": _parse_int(time_raw),
            "duration_sec": _parse_int(len_raw),
        }

    def play_tracks(self, paths: List[str], clear_queue: bool = True) -> Dict[str, Any]:
        """Ensure VLC GUI is open and atomically play or enqueue local track paths."""
        if not paths:
            return {"ok": False, "error": "No tracks provided."}

        with self._lock:
            was_running = self.is_running()
            ok, err = self.ensure_running()
            if not ok:
                return {"ok": False, "error": err or "Could not start VLC."}

            uris = [_path_to_vlc_uri(p) for p in paths]
            try:
                if clear_queue:
                    self.send_command("clear")
                    time.sleep(0.05)
                    self.send_command(f"add {uris[0]}")
                    if len(uris) > 1:
                        time.sleep(0.05)
                        self.send_commands([f"enqueue {u}" for u in uris[1:]])
                else:
                    if not was_running:
                        # Freshly launched empty VLC: auto-start first track, queue the rest
                        should_autostart = True
                    else:
                        st = self.get_status()
                        existing_pl = self.get_playlist()
                        should_autostart = (
                            st.get("state") == "stopped"
                            and not st.get("title")
                            and not existing_pl
                        )
                    if should_autostart:
                        self.send_command(f"add {uris[0]}")
                        if len(uris) > 1:
                            time.sleep(0.05)
                            self.send_commands([f"enqueue {u}" for u in uris[1:]])
                    else:
                        # VLC is already playing/paused or has queued tracks: append without interrupting
                        self.send_commands([f"enqueue {u}" for u in uris])
            except OSError as exc:
                return {"ok": False, "error": f"VLC RC command failed: {exc}"}

        return {
            "ok": True,
            "player": "vlc",
            "action": "play" if clear_queue else "enqueue",
            "count": len(paths),
            "now_playing": paths[0] if clear_queue else None,
            "queued": paths,
        }

    def pause(self) -> Dict[str, Any]:
        """Idempotently pause VLC if currently playing."""
        st = self.get_status()
        if not st.get("running"):
            return {"ok": False, "error": "VLC is not running."}
        if st.get("state") == "paused":
            return {"ok": True, "player": "vlc", "state": "paused", "note": "Already paused."}
        if st.get("state") == "stopped":
            return {"ok": True, "player": "vlc", "state": "stopped", "note": "Playback is stopped."}
        self.send_command("pause")
        return {"ok": True, "player": "vlc", "state": "paused", "title": st.get("title")}

    def resume(self) -> Dict[str, Any]:
        """Resume playback in VLC."""
        st = self.get_status()
        if not st.get("running"):
            return {"ok": False, "error": "VLC is not running."}
        if st.get("state") == "playing":
            return {"ok": True, "player": "vlc", "state": "playing", "title": st.get("title")}
        if st.get("state") == "paused":
            # VLC oldrc ignores 'play' while paused ("Type 'pause' to continue.");
            # 'pause' toggles paused -> playing in both oldrc and Lua rc.
            self.send_command("pause")
        else:
            out = self.send_command("play")
            if re.search(r"type\s+['\"]?pause['\"]?\s+to\s+continue", out, re.I):
                self.send_command("pause")
        return {"ok": True, "player": "vlc", "state": "playing", "title": st.get("title")}

    def stop(self) -> Dict[str, Any]:
        if not self.is_running():
            return {"ok": False, "error": "VLC is not running."}
        out = self.send_command("stop")
        if re.search(r"type\s+['\"]?pause['\"]?\s+to\s+continue", out, re.I):
            self.send_commands(["pause", "stop"])
        return {"ok": True, "player": "vlc", "state": "stopped"}

    def next_track(self) -> Dict[str, Any]:
        if not self.is_running():
            return {"ok": False, "error": "VLC is not running."}
        out = self.send_command("next")
        if re.search(r"type\s+['\"]?pause['\"]?\s+to\s+continue", out, re.I):
            self.send_commands(["pause", "next"])
        time.sleep(0.1)
        st = self.get_status()
        return {"ok": True, "player": "vlc", "state": st.get("state"), "title": st.get("title")}

    def prev_track(self) -> Dict[str, Any]:
        if not self.is_running():
            return {"ok": False, "error": "VLC is not running."}
        out = self.send_command("prev")
        if re.search(r"type\s+['\"]?pause['\"]?\s+to\s+continue", out, re.I):
            self.send_commands(["pause", "prev"])
        time.sleep(0.1)
        st = self.get_status()
        return {"ok": True, "player": "vlc", "state": st.get("state"), "title": st.get("title")}

    def clear(self) -> Dict[str, Any]:
        if not self.is_running():
            return {"ok": False, "error": "VLC is not running."}
        self.send_command("clear")
        return {"ok": True, "player": "vlc", "state": "cleared"}

    def set_volume(self, pct: int) -> Dict[str, Any]:
        if not self.is_running():
            return {"ok": False, "error": "VLC is not running."}
        clamped = max(0, min(100, pct))
        vlc_vol = round(clamped * 256 / 100)
        self.send_command(f"volume {vlc_vol}")
        return {"ok": True, "player": "vlc", "volume_pct": clamped}

    def set_shuffle(self, value: Optional[str] = None) -> Dict[str, Any]:
        if not self.is_running():
            return {"ok": False, "error": "VLC is not running."}
        v = (value or "").strip().lower()
        if v in ("on", "true", "1", "enable"):
            cmd = "random on"
        elif v in ("off", "false", "0", "disable"):
            cmd = "random off"
        else:
            cmd = "random"
        out = self.send_command(cmd)
        return {"ok": True, "player": "vlc", "shuffle": v or "toggled", "detail": out}

    def set_loop(self, value: Optional[str] = None) -> Dict[str, Any]:
        if not self.is_running():
            return {"ok": False, "error": "VLC is not running."}
        v = (value or "").strip().lower()
        if v in ("one", "track", "single", "repeat"):
            cmd = "repeat on"
        elif v in ("on", "all", "playlist", "true", "1"):
            cmd = "loop on"
        elif v in ("off", "false", "0", "none", "disable"):
            self.send_commands(["loop off", "repeat off"])
            return {"ok": True, "player": "vlc", "loop": "off"}
        else:
            cmd = "loop"
        out = self.send_command(cmd)
        return {"ok": True, "player": "vlc", "loop": v or "toggled", "detail": out}

    def get_playlist(self) -> List[str]:
        if not self.is_running():
            return []
        raw = self.send_command("playlist", read_timeout=0.35)
        items: List[str] = []
        in_media_library = False
        for line in raw.splitlines():
            s = line.strip()
            if not s or s.startswith("+----") or "returned 0" in s.lower():
                continue
            if re.match(r"^\|[\-\s\*\d]*Media Library$", s, re.I):
                in_media_library = True
                continue
            if in_media_library:
                continue
            if re.match(r"^\|[\-\s\*\d]*Playlist$", s, re.I):
                continue
            # Support both numbered ("| 3 - Track Name (03:45)") and unnumbered ("|  - Track Name (03:45)")
            m = re.match(r"^\|\s*\*?\s*(?:\d+\s*)?-\s*(.+)$", s)
            if m:
                entry = m.group(1).strip()
                if entry and entry.lower() not in ("playlist", "media library"):
                    items.append(entry)
        return items


# ---------------------------------------------------------------------------
# 2. Optional Linux Global Media Fallback (playerctl / MPRIS)
# ---------------------------------------------------------------------------

def playerctl_available() -> bool:
    return sys.platform.startswith("linux") and shutil.which("playerctl") is not None


def run_playerctl(args: List[str], timeout: float = 2.0) -> Tuple[bool, str]:
    if not playerctl_available():
        return False, "playerctl not installed"
    try:
        proc = subprocess.run(
            ["playerctl", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        return proc.returncode == 0, out
    except Exception as exc:
        return False, str(exc)


def mpris_control(action: str, value: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Fallback to Linux MPRIS (`playerctl`) when VLC isn't handling playback."""
    if not playerctl_available():
        return None

    ok_st, st_out = run_playerctl(["status"])
    if not ok_st:
        return None

    if action == "status":
        ok_meta, meta_out = run_playerctl(
            ["metadata", "--format", "{{playerName}}|{{title}}|{{artist}}|{{album}}"]
        )
        player_name, title, artist, album = ("mpris", None, None, None)
        if ok_meta and "|" in meta_out:
            parts = meta_out.split("|", 3)
            player_name = parts[0] or "mpris"
            title = parts[1] or None
            artist = parts[2] or None
            album = parts[3] or None
        return {
            "ok": True,
            "running": True,
            "player": player_name,
            "state": st_out.strip().lower(),
            "title": title,
            "artist": artist,
            "album": album,
        }

    cmd_map = {
        "pause": ["pause"],
        "resume": ["play"],
        "stop": ["stop"],
        "next": ["next"],
        "previous": ["previous"],
    }
    if action in cmd_map:
        ok, out = run_playerctl(cmd_map[action])
        if not ok:
            return {"ok": False, "player": "mpris", "error": out or f"playerctl {action} failed"}
        return {"ok": True, "player": "mpris", "action": action}

    if action == "volume" and value is not None:
        try:
            pct = max(0, min(100, int(float(value))))
        except ValueError:
            return {"ok": False, "error": f"Invalid volume value: {value!r}"}
        ok, out = run_playerctl(["volume", f"{pct / 100.0:.2f}"])
        if not ok:
            return {"ok": False, "player": "mpris", "error": out}
        return {"ok": True, "player": "mpris", "volume_pct": pct}

    if action == "shuffle":
        v = (value or "Toggle").capitalize()
        ok, out = run_playerctl(["shuffle", v if v in ("On", "Off", "Toggle") else "Toggle"])
        return {"ok": ok, "player": "mpris", "shuffle": v, "detail": out}

    if action == "loop":
        v = (value or "Playlist").capitalize()
        if v in ("One", "Track", "Single"):
            v = "Track"
        elif v in ("On", "All", "Playlist"):
            v = "Playlist"
        elif v in ("Off", "None"):
            v = "None"
        else:
            v = "Playlist"
        ok, out = run_playerctl(["loop", v])
        return {"ok": ok, "player": "mpris", "loop": v, "detail": out}

    return None


# ---------------------------------------------------------------------------
# 3. Local SQLite FTS5 Music Library Index
# ---------------------------------------------------------------------------

def get_default_music_dirs() -> List[Path]:
    """Discover local music directories without hardcoding a username."""
    dirs: List[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        try:
            resolved = p.expanduser().resolve()
        except Exception:
            return
        if resolved.is_dir():
            key = str(resolved)
            if key not in seen:
                seen.add(key)
                dirs.append(resolved)

    env_dirs = os.environ.get("OSIA_MUSIC_DIRS", "").strip()
    if env_dirs:
        for raw in env_dirs.split(os.pathsep):
            if raw.strip():
                _add(Path(raw.strip()))
        return dirs

    _add(Path("~/Music"))

    # Linux XDG user-dirs.dirs support
    xdg_file = Path("~/.config/user-dirs.dirs").expanduser()
    if xdg_file.is_file():
        try:
            for line in xdg_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                m = re.match(r'^\s*XDG_MUSIC_DIR\s*=\s*"?([^"\n]+)"?\s*$', line)
                if m:
                    val = m.group(1).replace("$HOME", str(Path.home()))
                    _add(Path(val))
        except Exception:
            pass

    return dirs


def _parse_duration_sec(raw: Any) -> float:
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        m = re.search(r"(\d+(?:\.\d+)?)", raw)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return 0.0
    return 0.0


def _infer_language_from_text(text: str) -> str:
    low = text.lower()
    if re.search(r"\b(bengali|bangla|kolkata|rabindra|bng)\b", low):
        return "bengali"
    if re.search(r"\b(hindi|bollywood|desi|filmi)\b", low):
        return "hindi"
    if re.search(r"\b(punjabi)\b", low):
        return "punjabi"
    if re.search(r"\b(tamil|telugu|malayalam|kannada)\b", low):
        return "south_indian"
    if re.search(r"\b(english)\b", low):
        return "english"
    return ""


def _infer_genre_from_text(text: str) -> str:
    low = text.lower()
    if re.search(r"\b(pop|synthpop|electropop)\b", low):
        return "pop"
    if re.search(r"\b(indie|folk|acoustic|unplugged)\b", low):
        return "indie"
    if re.search(r"\b(rock|metal|grunge|punk|alt)\b", low):
        return "rock"
    if re.search(r"\b(lofi|lo-fi|chill|ambient)\b", low):
        return "chill"
    if re.search(r"\b(hip[\s_-]?hop|rap|trap)\b", low):
        return "hip-hop"
    if re.search(r"\b(edm|electronic|dance|house|techno)\b", low):
        return "electronic"
    if re.search(r"\b(classical|instrumental|orchestra|piano|sitar)\b", low):
        return "classical"
    return ""


def _extract_audio_tags(file_path: Path) -> Dict[str, Any]:
    """Extract title, artist, album, genre, language, year, duration_sec."""
    title = ""
    artist = ""
    album = ""
    genre = ""
    language = ""
    year = ""
    duration_sec = 0.0

    # Attempt 1: tinytag (if installed)
    try:
        from tinytag import TinyTag  # type: ignore[import-not-found]

        tag = TinyTag.get(str(file_path))
        title = (tag.title or "").strip()
        artist = (tag.artist or tag.albumartist or "").strip()
        album = (tag.album or "").strip()
        genre = (tag.genre or "").strip()
        year = str(tag.year or "").strip()
        duration_sec = float(tag.duration or 0.0)
    except Exception:
        pass

    # Attempt 2: Reuse OSIA's zero-dep metadata_ops (mutagen / native binary / ffprobe)
    if (not title or not artist or not genre or not language) and _extract_single_file_metadata is not None:
        try:
            meta = _extract_single_file_metadata(file_path)
            title = title or str(meta.get("title", "")).strip()
            artist = artist or str(meta.get("artist", "")).strip()
            album = album or str(meta.get("album", "")).strip()
            genre = genre or str(meta.get("genre", "")).strip()
            language = language or str(meta.get("language", "")).strip()
            year = year or str(meta.get("date", "")).strip()
            if duration_sec <= 0.0 and meta.get("duration_sec"):
                duration_sec = _parse_duration_sec(meta.get("duration_sec"))
        except Exception:
            pass

    # Attempt 3: Filename fallback ("Artist - Title.mp3" or stem)
    stem = file_path.stem.strip()
    if not title:
        if " - " in stem and not artist:
            left, right = stem.split(" - ", 1)
            artist = left.strip()
            title = right.strip() or stem
        else:
            title = stem

    # Attempt 4: Folder + filename heuristics for missing language/genre (never overwrites real tags)
    hint_text = f"{file_path.parent.name} {stem}"
    if not language:
        language = _infer_language_from_text(hint_text)
    if not genre:
        genre = _infer_genre_from_text(hint_text)

    return {
        "title": title,
        "artist": artist,
        "album": album,
        "genre": genre,
        "language": language,
        "year": year,
        "duration_sec": round(duration_sec, 1),
    }


def _default_db_path() -> Path:
    return Path(__file__).resolve().parent.parent / "database" / "music_index.db"


class MusicLibraryIndex:
    """SQLite FTS5 index over local music folders with mtime-driven incremental sync."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        music_dirs: Optional[List[Path]] = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else _default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._explicit_dirs = music_dirs
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=10.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._init_schema()

    def _music_dirs(self) -> List[Path]:
        if self._explicit_dirs is not None:
            return [Path(d).expanduser().resolve() for d in self._explicit_dirs if Path(d).expanduser().is_dir()]
        with self._lock:
            rows = self._conn.execute(
                "SELECT dir_path FROM music_dirs ORDER BY added_at ASC"
            ).fetchall()
        if rows:
            active: List[Path] = []
            seen: set[str] = set()
            for r in rows:
                p = Path(str(r["dir_path"])).expanduser()
                if p.is_dir():
                    res_p = p.resolve()
                    key = str(res_p)
                    if key not in seen:
                        seen.add(key)
                        active.append(res_p)
            return active
        return get_default_music_dirs()

    def offline_music_dirs(self) -> List[str]:
        """Return saved music_dirs that are currently unmounted / unavailable."""
        if self._explicit_dirs is not None:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT dir_path FROM music_dirs ORDER BY added_at ASC"
            ).fetchall()
        offline: List[str] = []
        for r in rows:
            p_str = str(r["dir_path"])
            if not Path(p_str).expanduser().is_dir():
                offline.append(p_str)
        return offline

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS music_dirs (
                dir_path TEXT PRIMARY KEY,
                added_at REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS tracks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                artist TEXT NOT NULL DEFAULT '',
                album TEXT NOT NULL DEFAULT '',
                genre TEXT NOT NULL DEFAULT '',
                language TEXT NOT NULL DEFAULT '',
                year TEXT NOT NULL DEFAULT '',
                folder TEXT NOT NULL DEFAULT '',
                filename TEXT NOT NULL,
                duration_sec REAL NOT NULL DEFAULT 0.0,
                mtime REAL NOT NULL DEFAULT 0.0
            )
            """
        )
        # Auto-migrate existing tracks tables missing genre/language/year columns
        existing_cols = {r[1] for r in cur.execute("PRAGMA table_info(tracks)").fetchall()}
        migrated = False
        for col in ("genre", "language", "year"):
            if col not in existing_cols:
                cur.execute(f"ALTER TABLE tracks ADD COLUMN {col} TEXT NOT NULL DEFAULT ''")
                migrated = True

        # Ensure tracks_fts includes genre, language, year
        fts_cols = {r[1] for r in cur.execute("PRAGMA table_info(tracks_fts)").fetchall()}
        if migrated or ("genre" not in fts_cols):
            cur.execute("DROP TABLE IF EXISTS tracks_fts")
        cur.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS tracks_fts USING fts5(
                title, artist, album, genre, language, year, folder, filename,
                content='tracks', content_rowid='id',
                tokenize='unicode61 remove_diacritics 2'
            )
            """
        )
        if migrated or ("genre" not in fts_cols):
            cur.execute("INSERT INTO tracks_fts(tracks_fts) VALUES('rebuild')")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS dir_mtimes (
                dir_path TEXT PRIMARY KEY,
                mtime REAL NOT NULL
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_tracks_folder ON tracks(folder)")
        self._conn.commit()

    def _dirs_unchanged(self, roots: List[Path]) -> bool:
        """Fast <1ms check: verify tracked directory mtimes and root count."""
        cur = self._conn.cursor()
        rows = cur.execute("SELECT dir_path, mtime FROM dir_mtimes").fetchall()
        if not rows:
            return False
        tracked = {r["dir_path"]: float(r["mtime"]) for r in rows}
        for root in roots:
            if str(root) not in tracked:
                return False
        for d_str, old_mtime in tracked.items():
            try:
                st = os.stat(d_str)
                if abs(st.st_mtime - old_mtime) > 1e-4:
                    return False
            except OSError:
                return False
        return True

    def ensure_fresh(self, force: bool = False, prune_removed_dirs: bool = False) -> Dict[str, Any]:
        """Incrementally index new/modified audio files without wiping unmounted drives."""
        t0 = time.perf_counter()
        roots = self._music_dirs()
        offline = self.offline_music_dirs()
        with self._lock:
            if not force and roots and self._dirs_unchanged(roots):
                count_row = self._conn.execute("SELECT COUNT(*) AS c FROM tracks").fetchone()
                return {
                    "ok": True,
                    "reindexed": False,
                    "indexed_tracks": int(count_row["c"]) if count_row else 0,
                    "dirs": [str(r) for r in roots],
                    "offline_dirs": offline,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
                }

            cur = self._conn.cursor()
            existing_rows = cur.execute("SELECT path, mtime FROM tracks").fetchall()
            existing_mtimes = {r["path"]: float(r["mtime"]) for r in existing_rows}

            seen_paths: set[str] = set()
            dir_mtimes: Dict[str, float] = {}
            upserts: List[Tuple[str, str, str, str, str, str, str, str, str, float, float]] = []

            for root in roots:
                for dirpath, dirnames, filenames in os.walk(root):
                    dirnames[:] = [d for d in dirnames if d not in NOISY_DIRS and not d.startswith(".")]
                    try:
                        dir_mtimes[dirpath] = os.stat(dirpath).st_mtime
                    except OSError:
                        continue

                    dp = Path(dirpath)
                    folder_name = dp.name if dp != root else root.name
                    for fname in filenames:
                        fp = dp / fname
                        if fp.suffix.lower() not in AUDIO_EXTS:
                            continue
                        p_str = str(fp)
                        seen_paths.add(p_str)
                        try:
                            f_mtime = fp.stat().st_mtime
                        except OSError:
                            continue

                        prev_mtime = existing_mtimes.get(p_str)
                        if prev_mtime is not None and abs(prev_mtime - f_mtime) <= 1e-4 and not force:
                            continue

                        tags = _extract_audio_tags(fp)
                        upserts.append((
                            p_str,
                            tags["title"],
                            tags["artist"],
                            tags["album"],
                            tags["genre"],
                            tags["language"],
                            tags["year"],
                            folder_name,
                            fname,
                            float(tags["duration_sec"]),
                            float(f_mtime),
                        ))

            # Only prune tracks under currently mounted roots (NEVER wipe tracks on unmounted/offline drives!)
            root_prefixes = [str(r).rstrip(os.sep) + os.sep for r in roots]
            offline_prefixes = [o.rstrip(os.sep) + os.sep for o in offline]

            def _is_under_offline(p: str) -> bool:
                return any(p.startswith(pref) for pref in offline_prefixes)

            def _is_under_mounted(p: str) -> bool:
                return any(p.startswith(pref) for pref in root_prefixes)

            if prune_removed_dirs:
                deleted_paths = [
                    p for p in existing_mtimes
                    if p not in seen_paths and not _is_under_offline(p)
                ]
            else:
                deleted_paths = [
                    p for p in existing_mtimes
                    if p not in seen_paths and _is_under_mounted(p)
                ]

            if upserts:
                cur.executemany(
                    """
                    INSERT INTO tracks (
                        path, title, artist, album, genre, language, year,
                        folder, filename, duration_sec, mtime
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(path) DO UPDATE SET
                        title=excluded.title,
                        artist=excluded.artist,
                        album=excluded.album,
                        genre=excluded.genre,
                        language=excluded.language,
                        year=excluded.year,
                        folder=excluded.folder,
                        filename=excluded.filename,
                        duration_sec=excluded.duration_sec,
                        mtime=excluded.mtime
                    """,
                    upserts,
                )

            if deleted_paths:
                cur.executemany("DELETE FROM tracks WHERE path = ?", [(p,) for p in deleted_paths])

            cur.execute("DELETE FROM dir_mtimes")
            if dir_mtimes:
                cur.executemany(
                    "INSERT INTO dir_mtimes (dir_path, mtime) VALUES (?, ?)",
                    list(dir_mtimes.items()),
                )

            cur.execute("INSERT INTO tracks_fts(tracks_fts) VALUES('rebuild')")
            self._conn.commit()

            total_row = cur.execute("SELECT COUNT(*) AS c FROM tracks").fetchone()
            return {
                "ok": True,
                "reindexed": True,
                "added_or_updated": len(upserts),
                "removed": len(deleted_paths),
                "indexed_tracks": int(total_row["c"]) if total_row else 0,
                "dirs": [str(r) for r in roots],
                "offline_dirs": offline,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "path": row["path"],
            "title": row["title"],
            "artist": row["artist"],
            "album": row["album"],
            "genre": row["genre"] if "genre" in row.keys() else "",
            "language": row["language"] if "language" in row.keys() else "",
            "year": row["year"] if "year" in row.keys() else "",
            "folder": row["folder"],
            "filename": row["filename"],
            "duration_sec": row["duration_sec"],
        }

    def _read_playlist_file(self, playlist_path: Path) -> List[Dict[str, Any]]:
        tracks: List[Dict[str, Any]] = []
        base = playlist_path.parent
        ext = playlist_path.suffix.lower()
        try:
            text = playlist_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return tracks

        if ext in (".m3u", ".m3u8"):
            for line in text.splitlines():
                line_s = line.strip()
                if not line_s or line_s.startswith("#"):
                    continue
                cand = Path(line_s).expanduser()
                if not cand.is_absolute():
                    cand = (base / cand).resolve()
                if cand.is_file() and cand.suffix.lower() in AUDIO_EXTS:
                    tracks.append({
                        "path": str(cand),
                        "title": cand.stem,
                        "artist": "",
                        "album": "",
                        "folder": playlist_path.stem,
                        "filename": cand.name,
                        "duration_sec": 0.0,
                    })
        elif ext == ".pls":
            for line in text.splitlines():
                m = re.match(r"^\s*File\d+\s*=\s*(.+)$", line, re.I)
                if m:
                    cand = Path(m.group(1).strip()).expanduser()
                    if not cand.is_absolute():
                        cand = (base / cand).resolve()
                    if cand.is_file() and cand.suffix.lower() in AUDIO_EXTS:
                        tracks.append({
                            "path": str(cand),
                            "title": cand.stem,
                            "artist": "",
                            "album": "",
                            "folder": playlist_path.stem,
                            "filename": cand.name,
                            "duration_sec": 0.0,
                        })
        return tracks

    def search(self, query: str, limit: int = 25) -> Dict[str, Any]:
        """Resolve a song, artist, album, folder, or playlist path in <5ms."""
        t0 = time.perf_counter()
        self.ensure_fresh(force=False)
        q = (query or "").strip()
        if not q:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT * FROM tracks ORDER BY folder, title LIMIT ?",
                    (limit,),
                ).fetchall()
            return {
                "match_type": "all",
                "tracks": [self._row_to_dict(r) for r in rows],
                "total": len(rows),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        # Step A: Direct filesystem path
        expanded = Path(os.path.expanduser(q))
        if expanded.is_file():
            suf = expanded.suffix.lower()
            if suf in AUDIO_EXTS:
                tags = _extract_audio_tags(expanded)
                return {
                    "match_type": "path",
                    "tracks": [{
                        "path": str(expanded.resolve()),
                        "title": tags["title"],
                        "artist": tags["artist"],
                        "album": tags["album"],
                        "folder": expanded.parent.name,
                        "filename": expanded.name,
                        "duration_sec": tags["duration_sec"],
                    }],
                    "total": 1,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
                }
            if suf in PLAYLIST_EXTS:
                pl_tracks = self._read_playlist_file(expanded.resolve())[:limit]
                return {
                    "match_type": "playlist",
                    "tracks": pl_tracks,
                    "total": len(pl_tracks),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
                }
        elif expanded.is_dir():
            dir_tracks = []
            for p in sorted(expanded.rglob("*")):
                if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                    dir_tracks.append({
                        "path": str(p.resolve()),
                        "title": p.stem,
                        "artist": "",
                        "album": "",
                        "folder": p.parent.name,
                        "filename": p.name,
                        "duration_sec": 0.0,
                    })
                    if len(dir_tracks) >= limit:
                        break
            return {
                "match_type": "folder",
                "tracks": dir_tracks,
                "total": len(dir_tracks),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        # Step B: Folder / playlist name match
        raw_tokens = re.findall(r"[\w]+", q.lower())
        wants_folder = any(w in raw_tokens for w in ("folder", "playlist", "directory", "dir", "album"))
        clean_tokens = [t for t in raw_tokens if t not in _FILLER_WORDS]
        clean_q = " ".join(clean_tokens) if clean_tokens else q.lower()

        with self._lock:
            folder_rows = self._conn.execute(
                "SELECT DISTINCT folder FROM tracks WHERE folder != ''"
            ).fetchall()
            folders = [str(r["folder"]) for r in folder_rows]
            matched_folder: Optional[str] = None
            for f in folders:
                fl = f.lower()
                if fl == clean_q or fl == q.lower():
                    matched_folder = f
                    break
            if matched_folder is None and wants_folder and clean_tokens:
                for f in folders:
                    fl = f.lower()
                    if all(tok in fl for tok in clean_tokens):
                        matched_folder = f
                        break

            if matched_folder is not None:
                rows = self._conn.execute(
                    "SELECT * FROM tracks WHERE folder = ? ORDER BY title LIMIT ?",
                    (matched_folder, limit),
                ).fetchall()
                if rows:
                    return {
                        "match_type": "folder",
                        "tracks": [self._row_to_dict(r) for r in rows],
                        "total": len(rows),
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
                    }

            # Check .m3u/.m3u8/.pls files inside music roots
            for root in self._music_dirs():
                for pl in root.rglob("*"):
                    if pl.is_file() and pl.suffix.lower() in PLAYLIST_EXTS:
                        if pl.stem.lower() == clean_q or (
                            wants_folder and clean_tokens and all(t in pl.stem.lower() for t in clean_tokens)
                        ):
                            pl_tracks = self._read_playlist_file(pl)[:limit]
                            if pl_tracks:
                                return {
                                    "match_type": "playlist",
                                    "tracks": pl_tracks,
                                    "total": len(pl_tracks),
                                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
                                }

            # Step C: FTS5 BM25 search (title, artist, album, genre, language, year, folder, filename)
            search_tokens = clean_tokens or raw_tokens
            if search_tokens:
                fts_and = " ".join(f'"{t}"*' for t in search_tokens)
                rows = self._conn.execute(
                    """
                    SELECT t.*
                    FROM tracks_fts f
                    JOIN tracks t ON t.id = f.rowid
                    WHERE tracks_fts MATCH ?
                    ORDER BY bm25(tracks_fts, 3.0, 2.5, 1.5, 2.5, 2.0, 1.0, 2.0, 1.0)
                    LIMIT ?
                    """,
                    (fts_and, limit),
                ).fetchall()
                if not rows and len(search_tokens) > 1:
                    fts_or = " OR ".join(f'"{t}"*' for t in search_tokens)
                    rows = self._conn.execute(
                        """
                        SELECT t.*
                        FROM tracks_fts f
                        JOIN tracks t ON t.id = f.rowid
                        WHERE tracks_fts MATCH ?
                        ORDER BY bm25(tracks_fts, 3.0, 2.5, 1.5, 2.5, 2.0, 1.0, 2.0, 1.0)
                        LIMIT ?
                        """,
                        (fts_or, limit),
                    ).fetchall()
                # Mood / genre intent expansion when literal tokens miss
                if not rows:
                    expanded_terms: List[str] = []
                    for tok in search_tokens:
                        for syn in _MOOD_GENRE_EXPANSIONS.get(tok, []):
                            if syn not in expanded_terms:
                                expanded_terms.append(syn)
                    if expanded_terms:
                        fts_mood = " OR ".join(f'"{t}"*' for t in expanded_terms)
                        rows = self._conn.execute(
                            """
                            SELECT t.*
                            FROM tracks_fts f
                            JOIN tracks t ON t.id = f.rowid
                            WHERE tracks_fts MATCH ?
                            ORDER BY bm25(tracks_fts, 3.0, 2.5, 1.5, 2.5, 2.0, 1.0, 2.0, 1.0)
                            LIMIT ?
                            """,
                            (fts_mood, limit),
                        ).fetchall()
                        if rows:
                            return {
                                "match_type": "mood_genre",
                                "tracks": [self._row_to_dict(r) for r in rows],
                                "total": len(rows),
                                "offline_dirs": self.offline_music_dirs(),
                                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
                            }
                if rows:
                    return {
                        "match_type": "fts5",
                        "tracks": [self._row_to_dict(r) for r in rows],
                        "total": len(rows),
                        "offline_dirs": self.offline_music_dirs(),
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
                    }

            # Step D: LIKE fallback
            like_pat = f"%{clean_q}%"
            rows = self._conn.execute(
                """
                SELECT * FROM tracks
                WHERE LOWER(title) LIKE ?
                   OR LOWER(artist) LIKE ?
                   OR LOWER(album) LIKE ?
                   OR LOWER(genre) LIKE ?
                   OR LOWER(language) LIKE ?
                   OR LOWER(folder) LIKE ?
                   OR LOWER(filename) LIKE ?
                ORDER BY title
                LIMIT ?
                """,
                (like_pat, like_pat, like_pat, like_pat, like_pat, like_pat, like_pat, limit),
            ).fetchall()
            return {
                "match_type": "like" if rows else "none",
                "tracks": [self._row_to_dict(r) for r in rows],
                "total": len(rows),
                "offline_dirs": self.offline_music_dirs(),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

    def list_playlists(self) -> Dict[str, Any]:
        """List music subfolders and playlist files with track counts."""
        self.ensure_fresh(force=False)
        with self._lock:
            rows = self._conn.execute(
                "SELECT folder, COUNT(*) AS track_count FROM tracks GROUP BY folder ORDER BY folder"
            ).fetchall()
        folders = [
            {"name": r["folder"], "track_count": int(r["track_count"])}
            for r in rows
            if r["folder"]
        ]

        playlist_files: List[Dict[str, str]] = []
        for root in self._music_dirs():
            for p in root.rglob("*"):
                if p.is_file() and p.suffix.lower() in PLAYLIST_EXTS:
                    playlist_files.append({"name": p.stem, "path": str(p)})

        return {
            "ok": True,
            "folders": folders,
            "playlist_files": playlist_files,
        }

    def list_tracks(self, folder: Optional[str] = None, limit: int = 150) -> Dict[str, Any]:
        """Return a compact, folder-grouped catalog of tracks for LLM curation."""
        self.ensure_fresh(force=False)
        capped = max(1, min(200, limit))
        folder_q = (folder or "").strip()

        with self._lock:
            if folder_q:
                rows = self._conn.execute(
                    """
                    SELECT folder, artist, title, genre, language
                    FROM tracks
                    WHERE LOWER(folder) = LOWER(?) OR LOWER(folder) LIKE LOWER(?)
                    ORDER BY folder, artist, title
                    LIMIT ?
                    """,
                    (folder_q, f"%{folder_q}%", capped),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT folder, artist, title, genre, language
                    FROM tracks
                    ORDER BY folder, artist, title
                    LIMIT ?
                    """,
                    (capped,),
                ).fetchall()
            total_row = self._conn.execute("SELECT COUNT(*) AS c FROM tracks").fetchone()

        by_folder: Dict[str, List[str]] = {}
        for r in rows:
            fld = str(r["folder"] or "Library")
            artist = str(r["artist"] or "").strip()
            title = str(r["title"] or "").strip()
            label = f"{artist} - {title}" if artist else title
            tags = [t for t in (str(r["genre"] or "").strip(), str(r["language"] or "").strip()) if t]
            if tags:
                label = f"{label} [{'/'.join(tags)}]"
            by_folder.setdefault(fld, []).append(label)

        return {
            "ok": True,
            "action": "list_tracks",
            "folder_filter": folder_q or None,
            "returned": len(rows),
            "total_in_library": int(total_row["c"]) if total_row else 0,
            "by_folder": by_folder,
            "offline_dirs": self.offline_music_dirs(),
        }

    def add_music_dir(self, path: str, replace: bool = False) -> Dict[str, Any]:
        """Persist a music directory in SQLite and immediately reindex."""
        raw = (path or "").strip()
        if not raw:
            return {"ok": False, "error": "Please provide a directory path."}
        target = Path(os.path.expanduser(raw))
        if not target.is_dir():
            return {"ok": False, "error": f"Directory does not exist: {raw!r}"}
        resolved = str(target.resolve())

        with self._lock:
            cur = self._conn.cursor()
            if replace:
                cur.execute("DELETE FROM music_dirs")
            else:
                existing = cur.execute("SELECT COUNT(*) AS c FROM music_dirs").fetchone()
                if not existing or int(existing["c"]) == 0:
                    now_ts = time.time()
                    for default_dir in get_default_music_dirs():
                        cur.execute(
                            "INSERT OR IGNORE INTO music_dirs (dir_path, added_at) VALUES (?, ?)",
                            (str(default_dir), now_ts),
                        )
            cur.execute(
                "INSERT OR REPLACE INTO music_dirs (dir_path, added_at) VALUES (?, ?)",
                (resolved, time.time()),
            )
            self._conn.commit()
            saved = [
                str(r["dir_path"])
                for r in cur.execute("SELECT dir_path FROM music_dirs ORDER BY added_at ASC").fetchall()
            ]

        idx_res = self.ensure_fresh(force=True, prune_removed_dirs=replace)
        return {
            "ok": True,
            "action": "set_dir" if replace else "add_dir",
            "path": resolved,
            "saved_dirs": saved,
            "indexed_tracks": idx_res.get("indexed_tracks", 0),
            "elapsed_ms": idx_res.get("elapsed_ms", 0.0),
        }

    def remove_music_dir(self, path: str) -> Dict[str, Any]:
        """Remove a saved music directory from SQLite and reindex."""
        raw = (path or "").strip()
        if not raw:
            return {"ok": False, "error": "Please provide a directory path to remove."}
        candidates = {raw}
        try:
            candidates.add(str(Path(os.path.expanduser(raw)).resolve()))
        except Exception:
            pass

        with self._lock:
            cur = self._conn.cursor()
            deleted = 0
            for cand in candidates:
                cur.execute("DELETE FROM music_dirs WHERE dir_path = ?", (cand,))
                deleted += cur.rowcount
            self._conn.commit()
            saved = [
                str(r["dir_path"])
                for r in cur.execute("SELECT dir_path FROM music_dirs ORDER BY added_at ASC").fetchall()
            ]

        idx_res = self.ensure_fresh(force=True, prune_removed_dirs=True)
        return {
            "ok": deleted > 0,
            "action": "remove_dir",
            "removed": deleted > 0,
            "saved_dirs": saved,
            "indexed_tracks": idx_res.get("indexed_tracks", 0),
            "error": None if deleted > 0 else f"Directory was not in saved music folders: {raw!r}",
        }

    def list_music_dirs(self) -> Dict[str, Any]:
        """List saved music directories (with mount/existence status) and active defaults."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT dir_path FROM music_dirs ORDER BY added_at ASC"
            ).fetchall()
        saved = [
            {"path": str(r["dir_path"]), "exists": Path(str(r["dir_path"])).is_dir()}
            for r in rows
        ]
        active = [str(p) for p in self._music_dirs()]
        return {
            "ok": True,
            "action": "list_dirs",
            "saved_dirs": saved,
            "active_dirs": active,
        }


# ---------------------------------------------------------------------------
# Lazy Singletons & Startup Pre-Index Hook
# ---------------------------------------------------------------------------

_vlc_client = VLCClient()
_library_lock = threading.Lock()
_library_index: Optional[MusicLibraryIndex] = None


def get_music_library() -> MusicLibraryIndex:
    global _library_index
    if _library_index is None:
        with _library_lock:
            if _library_index is None:
                _library_index = MusicLibraryIndex()
    return _library_index


def ensure_library_indexed() -> Dict[str, Any]:
    """Startup hook called in background thread by backend/api.py."""
    return get_music_library().ensure_fresh(force=False)


# ---------------------------------------------------------------------------
# 4. Tool Schemas, Execution Functions & Registry Registration
# ---------------------------------------------------------------------------

class MusicControlSchema(BaseModel):
    action: Literal[
        "play", "enqueue", "pause", "resume", "stop",
        "next", "previous", "volume", "shuffle", "loop", "status", "clear",
    ] = Field(description="Playback or queue action to perform.")
    query: Optional[Union[str, List[str]]] = Field(
        default=None,
        description=(
            "Song, artist, album, folder name, file path, or list of songs/paths for 'play'/'enqueue'. "
            "An artist or folder query auto-queues all matching tracks in one call."
        ),
    )
    value: Optional[str] = Field(
        default=None,
        description="Optional value for volume (0-100), shuffle (on/off), or loop (on/off/one).",
    )


class MusicLibrarySchema(BaseModel):
    action: Literal[
        "search", "list_tracks", "list_playlists", "reindex", "queue",
        "add_dir", "set_dir", "remove_dir", "list_dirs",
    ] = Field(
        description=(
            "Library action: search, list_tracks (compact catalog for picking songs by vibe/language), "
            "list_playlists, reindex, queue, or manage music folders (add_dir, set_dir, remove_dir, list_dirs)."
        )
    )
    query: Optional[str] = Field(
        default=None,
        description="Search query, optional folder name for 'list_tracks', or path for 'add_dir'/'set_dir'/'remove_dir'.",
    )
    limit: int = Field(
        default=20,
        description="Max tracks to return (clamped to 1-50 for search, 1-200 for list_tracks).",
    )


def music_control(
    action: str,
    query: Optional[Union[str, List[str]]] = None,
    value: Optional[str] = None,
) -> Dict[str, Any]:
    """Control music playback and queuing via VLC GUI TCP RC (or MPRIS fallback)."""
    act = (action or "").strip().lower()
    if act in ("prev", "back"):
        act = "previous"
    elif act in ("unpause",):
        act = "resume"
    elif act in ("queue", "add"):
        act = "enqueue"
    elif act in ("repeat",):
        act = "loop"

    # 1. Play / Enqueue with query (string or batch list) -> resolve in local SQLite FTS5 index & launch VLC if needed
    if act in ("play", "enqueue") and query:
        lib = get_music_library()
        chosen: List[Dict[str, Any]] = []
        seen_paths: set[str] = set()
        match_type = "batch"
        search_ms = 0.0

        if isinstance(query, list):
            for q_item in query:
                q_str = q_item.strip()
                if not q_str:
                    continue
                res = lib.search(q_str, limit=25)
                search_ms += float(res.get("elapsed_ms", 0.0))
                item_tracks = res.get("tracks", [])
                if not item_tracks:
                    continue
                mt = res.get("match_type", "")
                picked = item_tracks if mt in ("folder", "playlist") else [item_tracks[0]]
                for tr in picked:
                    if tr["path"] not in seen_paths:
                        seen_paths.add(tr["path"])
                        chosen.append(tr)
            if not chosen:
                return {
                    "ok": False,
                    "action": act,
                    "query": query,
                    "error": f"No local tracks matched {query!r}.",
                    "hint": (
                        "Call music_library(action='list_tracks') to inspect the compact library catalog, "
                        "pick matching songs by artist/title, then call music_control(action='play', query=[...]) in one call."
                    ),
                }
        else:
            res = lib.search(query, limit=50)
            search_ms = float(res.get("elapsed_ms", 0.0))
            tracks = res.get("tracks", [])
            if not tracks:
                idx_status = lib.ensure_fresh(force=False)
                offline = idx_status.get("offline_dirs", [])
                if offline:
                    return {
                        "ok": False,
                        "action": act,
                        "query": query,
                        "offline_dirs": offline,
                        "error": f"Saved music drive/folder is currently unmounted or offline: {offline}. Mount the drive and retry.",
                    }
                if idx_status.get("indexed_tracks", 0) == 0:
                    return {
                        "ok": False,
                        "action": act,
                        "query": query,
                        "indexed_tracks": 0,
                        "error": "No music folders configured or indexed yet (0 tracks).",
                        "hint": (
                            "Find the user's music folder with find_files/list_directory "
                            "and save it permanently via music_library(action='add_dir', query='<dir_path>'), "
                            "then retry music_control."
                        ),
                    }
                return {
                    "ok": False,
                    "action": act,
                    "query": query,
                    "error": f"No local tracks matched {query!r}.",
                    "hint": (
                        "Call music_library(action='list_tracks') to inspect the compact library catalog, "
                        "pick matching songs by artist/title, then call music_control(action='play', query=[...]) in one call."
                    ),
                }

            match_type = str(res.get("match_type", ""))
            if match_type in ("folder", "playlist", "path"):
                chosen = tracks
            else:
                q_low = query.strip().lower()
                exact_title = tracks[0]["title"].strip().lower() == q_low
                chosen = [tracks[0]] if exact_title else tracks[:25]

        paths = [t["path"] for t in chosen]
        play_res = _vlc_client.play_tracks(paths, clear_queue=(act == "play"))
        if play_res.get("ok"):
            play_res["match_type"] = match_type
            play_res["search_ms"] = round(search_ms, 2)
            play_res["track"] = chosen[0]["title"]
            play_res["tracks"] = [t["title"] for t in chosen]
            if chosen[0].get("artist"):
                play_res["artist"] = chosen[0]["artist"]
        return play_res

    # 2. Play/Resume without query: check VLC first, else MPRIS, else start VLC
    if act == "play" and not query:
        if _vlc_client.is_running():
            return _vlc_client.resume()
        mpris = mpris_control("resume")
        if mpris is not None:
            return mpris
        ok, err = _vlc_client.ensure_running()
        if not ok:
            return {"ok": False, "error": err or "Could not start VLC."}
        return _vlc_client.resume()

    if act == "enqueue" and not query:
        return {"ok": False, "error": "Please provide a 'query' (song, artist, or folder) to enqueue."}

    # 3. Non-spawning transport / status actions: use VLC if running, else MPRIS fallback
    vlc_running = _vlc_client.is_running()
    if vlc_running:
        vlc_st = _vlc_client.get_status()
        # If VLC is open but idle/stopped and an external MPRIS player is actively playing/paused,
        # let MPRIS handle transport controls seamlessly.
        if vlc_st.get("state") == "stopped" and act in ("pause", "resume", "next", "previous", "stop", "status"):
            mpris = mpris_control(act, value)
            if mpris is not None and mpris.get("state") in ("playing", "paused"):
                return mpris

        if act == "status":
            return {"ok": True, **vlc_st}
        if act == "pause":
            return _vlc_client.pause()
        if act == "resume":
            return _vlc_client.resume()
        if act == "stop":
            return _vlc_client.stop()
        if act == "next":
            return _vlc_client.next_track()
        if act == "previous":
            return _vlc_client.prev_track()
        if act == "clear":
            return _vlc_client.clear()
        if act == "volume":
            if value is None:
                return {"ok": True, "player": "vlc", "volume_pct": vlc_st.get("volume_pct")}
            try:
                pct = int(float(value))
            except ValueError:
                return {"ok": False, "error": f"Invalid volume value: {value!r} (expected 0-100)."}
            return _vlc_client.set_volume(pct)
        if act == "shuffle":
            return _vlc_client.set_shuffle(value)
        if act == "loop":
            return _vlc_client.set_loop(value)

    # VLC not running -> try Linux MPRIS fallback without spawning VLC
    mpris = mpris_control(act, value)
    if mpris is not None:
        return mpris

    return {
        "ok": False,
        "error": "No active media player found (VLC is not running and no MPRIS player is active).",
    }


def music_library(
    action: str,
    query: Optional[str] = None,
    limit: int = 20,
) -> Dict[str, Any]:
    """Browse, search, list playlists, inspect VLC queue, or reindex local music."""
    act = (action or "").strip().lower()
    lib = get_music_library()

    if act == "search":
        safe_limit = min(max((limit or 20), 1), 50)
        res = lib.search(query or "", limit=safe_limit)
        return {"ok": True, "action": "search", **res}
    if act in ("list_tracks", "list_folder_tracks", "browse"):
        raw_lim = limit or 20
        eff_limit = 150 if raw_lim == 20 else min(max(raw_lim, 1), 200)
        return lib.list_tracks(folder=query, limit=eff_limit)
    if act == "list_playlists":
        res = lib.list_playlists()
        return {"action": "list_playlists", **res}
    if act == "reindex":
        res = lib.ensure_fresh(force=True)
        return {"action": "reindex", **res}
    if act == "queue":
        if not _vlc_client.is_running():
            return {"ok": True, "action": "queue", "running": False, "tracks": []}
        items = _vlc_client.get_playlist()
        return {"ok": True, "action": "queue", "running": True, "tracks": items, "count": len(items)}
    if act == "add_dir":
        return lib.add_music_dir(query or "", replace=False)
    if act == "set_dir":
        return lib.add_music_dir(query or "", replace=True)
    if act == "remove_dir":
        return lib.remove_music_dir(query or "")
    if act == "list_dirs":
        return lib.list_music_dirs()

    return {"ok": False, "error": f"Unknown music_library action: {action!r}"}


def register_music_ops_tools(registry: Any) -> None:
    """Register music_control and music_library into the OSIA ToolRegistry."""
    registry.register(
        name="music_control",
        description=(
            "Control VLC playback/queue (or MPRIS). Pass an artist/folder or list of tracks in ONE call "
            "to auto-queue all matches (e.g. action='play', query='Anuv Jain')."
        ),
        schema=MusicControlSchema,
        func=music_control,
        is_destructive=False,
        domain="core",
        parameter_aliases={
            "cmd": "action",
            "command": "action",
            "q": "query",
            "queries": "query",
            "song": "query",
            "songs": "query",
            "track": "query",
            "tracks": "query",
            "path": "query",
            "paths": "query",
            "artist": "query",
            "folder": "query",
            "val": "value",
            "level": "value",
        },
    )
    registry.register(
        name="music_library",
        description=(
            "Search the local SQLite FTS5 music library, list playlists/queue, reindex, "
            "or persistently save/change music folders (add_dir, set_dir, remove_dir, list_dirs)."
        ),
        schema=MusicLibrarySchema,
        func=music_library,
        is_destructive=False,
        domain="core",
        parameter_aliases={
            "cmd": "action",
            "q": "query",
            "path": "query",
            "dir": "query",
            "folder": "query",
            "directory": "query",
            "k": "limit",
        },
    )
