"""
Unit & integration tests for OSIA music_ops (VLC TCP RC, SQLite FTS5 index,
playerctl fallback, tool_registry integration, and persona wiring).
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Dict, List, Tuple
from unittest.mock import patch

import pytest

OSIA_ROOT = Path(__file__).resolve().parent.parent
if str(OSIA_ROOT) not in sys.path:
    sys.path.insert(0, str(OSIA_ROOT))

from tools import music_ops
from tools.music_ops import (
    MusicLibraryIndex,
    VLCClient,
    build_vlc_launch_cmd,
    find_vlc_executable,
    music_control,
    music_library,
)
from tools.tool_registry import CANONICAL_PACK_ORDER, search_tools, tool_registry


def _write_dummy_wav(path: Path, duration_frames: int = 800) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x00\x00" * duration_frames)


class _MockVLCRCServer:
    """In-process TCP server simulating VLC's oldrc/rc protocol."""

    def __init__(self) -> None:
        self.commands: List[str] = []
        self.state: str = "stopped"
        self.volume: int = 128  # 50%
        self.title: str = "Bawra Mann"
        self.current_uri: str = "file:///tmp/Bawra%20Mann.mp3"
        self.queue: List[str] = []
        self._stop_event = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self.port: int = self._sock.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop_event.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

    def _handle_conn(self, conn: socket.socket) -> None:
        with conn:
            conn.sendall(b"VLC media player 3.0.20\r\n> ")
            buf = b""
            while not self._stop_event.is_set():
                try:
                    data = conn.recv(4096)
                except OSError:
                    break
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    line_b, buf = buf.split(b"\n", 1)
                    cmd = line_b.decode("utf-8", errors="replace").strip()
                    if not cmd:
                        continue
                    self.commands.append(cmd)
                    resp = self._dispatch(cmd)
                    conn.sendall((resp + "\r\n> ").encode("utf-8"))

    def _dispatch(self, cmd: str) -> str:
        low = cmd.lower()
        if low == "clear":
            self.queue.clear()
            self.state = "stopped"
            return ""
        if low.startswith("add "):
            uri = cmd[4:].strip()
            self.queue.append(uri)
            self.current_uri = uri
            self.title = Path(uri.replace("file://", "")).stem
            self.state = "playing"
            return ""
        if low.startswith("enqueue "):
            uri = cmd[8:].strip()
            self.queue.append(uri)
            return ""
        if low == "play":
            self.state = "playing"
            return ""
        if low == "pause":
            self.state = "paused" if self.state == "playing" else "playing"
            return ""
        if low == "stop":
            self.state = "stopped"
            return ""
        if low == "next":
            if len(self.queue) > 1:
                self.current_uri = self.queue[1]
            self.state = "playing"
            return ""
        if low == "prev":
            if self.queue:
                self.current_uri = self.queue[0]
            self.state = "playing"
            return ""
        if low.startswith("volume "):
            self.volume = int(cmd.split()[1])
            return ""
        if low.startswith("random") or low.startswith("loop") or low.startswith("repeat"):
            return ""
        if low == "status":
            return (
                f"( new input: {self.current_uri} )\n"
                f"( audio volume: {self.volume} )\n"
                f"( state {self.state} )"
            )
        if low == "get_title":
            return self.title
        if low == "get_time":
            return "42"
        if low == "get_length":
            return "210"
        if low == "playlist":
            lines = ["+----[ Playlist - playlist ]"]
            for idx, item in enumerate(self.queue, 1):
                lines.append(f"| {idx} - {item} (03:30)")
            lines.append("+----[ End of playlist ]")
            return "\n".join(lines)
        return ""

    def close(self) -> None:
        self._stop_event.set()
        try:
            self._sock.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# 1. VLC Discovery & Launch Command Tests
# ---------------------------------------------------------------------------

def test_build_vlc_launch_cmd_linux_and_windows() -> None:
    linux_cmd = build_vlc_launch_cmd("/usr/bin/vlc", "127.0.0.1", 50000, platform="linux")
    assert linux_cmd == [
        "/usr/bin/vlc", "--extraintf", "oldrc", "--rc-fake-tty", "--rc-host=127.0.0.1:50000"
    ]
    assert "-I" not in linux_cmd and "dummy" not in linux_cmd

    win_cmd = build_vlc_launch_cmd(
        r"C:\Program Files\VideoLAN\VLC\vlc.exe", "127.0.0.1", 50000, platform="win32"
    )
    assert win_cmd == [
        r"C:\Program Files\VideoLAN\VLC\vlc.exe",
        "--extraintf", "rc", "--rc-host=127.0.0.1:50000",
    ]


def test_find_vlc_executable_env_and_fallback(tmp_path: Path) -> None:
    fake_vlc = tmp_path / "vlc"
    fake_vlc.write_text("#!/bin/sh\n", encoding="utf-8")

    with patch.dict(os.environ, {"OSIA_VLC_PATH": str(fake_vlc)}):
        assert find_vlc_executable() == str(fake_vlc)

    with patch.dict(os.environ, {"OSIA_VLC_PATH": ""}):
        with patch("tools.music_ops.shutil.which", return_value="/usr/bin/vlc"):
            assert find_vlc_executable() == "/usr/bin/vlc"

        with patch("tools.music_ops.shutil.which", return_value=None):
            with patch("tools.music_ops.sys.platform", "win32"):
                with patch("tools.music_ops.os.path.isfile", side_effect=lambda p: "Program Files\\VideoLAN" in p):
                    assert find_vlc_executable() == r"C:\Program Files\VideoLAN\VLC\vlc.exe"


# ---------------------------------------------------------------------------
# 2. VLCClient TCP RC Protocol Tests
# ---------------------------------------------------------------------------

def test_vlc_client_playback_queue_volume_and_idempotent_pause(tmp_path: Path) -> None:
    srv = _MockVLCRCServer()
    try:
        client = VLCClient(host="127.0.0.1", port=srv.port)
        assert client.is_running() is True

        song1 = tmp_path / "Anupam Roy - Amake Amar Moto.wav"
        song2 = tmp_path / "Acoustic Café #1.wav"
        _write_dummy_wav(song1)
        _write_dummy_wav(song2)

        res = client.play_tracks([str(song1), str(song2)], clear_queue=True)
        assert res["ok"] is True
        assert res["count"] == 2
        assert srv.commands[:3] == [
            "clear",
            f"add {song1.resolve().as_uri()}",
            f"enqueue {song2.resolve().as_uri()}",
        ]
        assert srv.state == "playing"

        # Status check
        st = client.get_status()
        assert st["state"] == "playing"
        assert st["volume_pct"] == 50
        assert st["position_sec"] == 42
        assert st["duration_sec"] == 210

        # Idempotent pause: calling pause twice must NOT toggle back to playing
        p1 = client.pause()
        assert p1["state"] == "paused"
        assert srv.state == "paused"
        p2 = client.pause()
        assert p2["state"] == "paused"
        assert srv.state == "paused"

        # Resume, next, prev, volume, shuffle, loop, playlist, stop
        assert client.resume()["state"] == "playing"
        assert client.set_volume(75)["volume_pct"] == 75
        assert srv.volume == round(75 * 256 / 100)
        assert client.set_shuffle("on")["shuffle"] == "on"
        assert client.set_loop("one")["loop"] == "one"
        assert "repeat on" in srv.commands
        assert client.set_loop("off")["loop"] == "off"
        assert "loop off" in srv.commands and "repeat off" in srv.commands

        pl = client.get_playlist()
        assert len(pl) == 2

        client.next_track()
        client.prev_track()
        assert client.stop()["state"] == "stopped"
        assert client.clear()["state"] == "cleared"
    finally:
        srv.close()


# ---------------------------------------------------------------------------
# 3. SQLite FTS5 MusicLibraryIndex Tests
# ---------------------------------------------------------------------------

def test_music_library_fts5_folder_playlist_and_incremental_sync(tmp_path: Path) -> None:
    music_root = tmp_path / "Music"
    acoustic_dir = music_root / "acoustic"
    rock_dir = music_root / "rock"
    _write_dummy_wav(acoustic_dir / "Anupam Roy - Amake Amar Moto.wav")
    _write_dummy_wav(acoustic_dir / "Prateek Kuhad - Cold Mess.wav")
    _write_dummy_wav(rock_dir / "Fossils - Hasnuhana.wav")

    m3u = music_root / "late_night.m3u"
    m3u.write_text(
        "#EXTM3U\nacoustic/Prateek Kuhad - Cold Mess.wav\nrock/Fossils - Hasnuhana.wav\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "music_index.db"
    idx = MusicLibraryIndex(db_path=db_path, music_dirs=[music_root])

    res = idx.ensure_fresh()
    assert res["ok"] is True
    assert res["reindexed"] is True
    assert res["indexed_tracks"] == 3

    # Second call with unchanged mtimes should skip walking (<5ms)
    res2 = idx.ensure_fresh()
    assert res2["reindexed"] is False
    assert res2["indexed_tracks"] == 3

    # FTS5 artist search
    s1 = idx.search("Anupam Roy")
    assert s1["match_type"] == "fts5"
    assert s1["total"] == 1
    assert "Amake Amar Moto" in s1["tracks"][0]["title"]
    assert s1["elapsed_ms"] < 50.0

    # Folder query ("my acoustic folder")
    s2 = idx.search("my acoustic folder")
    assert s2["match_type"] == "folder"
    assert s2["total"] == 2

    # Playlist query
    s3 = idx.search("late_night playlist")
    assert s3["match_type"] == "playlist"
    assert s3["total"] == 2

    # List playlists
    pl_list = idx.list_playlists()
    assert {f["name"] for f in pl_list["folders"]} == {"acoustic", "rock"}
    assert len(pl_list["playlist_files"]) == 1

    # Incremental add + delete pruning
    new_song = rock_dir / "Artcell - Oniket Prantor.wav"
    _write_dummy_wav(new_song)
    os.utime(rock_dir, None)
    (acoustic_dir / "Prateek Kuhad - Cold Mess.wav").unlink()
    os.utime(acoustic_dir, None)

    res3 = idx.ensure_fresh(force=True)
    assert res3["indexed_tracks"] == 3
    assert idx.search("Oniket Prantor")["total"] == 1
    assert idx.search("Cold Mess")["total"] == 0


# ---------------------------------------------------------------------------
# 4. MPRIS Fallback (Does Not Spawn VLC on Pause/Status)
# ---------------------------------------------------------------------------

def test_mpris_fallback_when_vlc_not_running(tmp_path: Path) -> None:
    stopped_client = VLCClient(host="127.0.0.1", port=59999)
    with patch.object(music_ops, "_vlc_client", stopped_client):
        with patch.object(stopped_client, "ensure_running") as mock_ensure:
            with patch("tools.music_ops.playerctl_available", return_value=True):
                with patch(
                    "tools.music_ops.run_playerctl",
                    side_effect=[
                        (True, "Playing"),
                        (True, ""),
                    ],
                ):
                    res = music_control("pause")
                    assert res["ok"] is True
                    assert res["player"] == "mpris"
                    mock_ensure.assert_not_called()


# ---------------------------------------------------------------------------
# 5. Tool Registry & Persona Integration Tests
# ---------------------------------------------------------------------------

def test_tool_registry_and_persona_integration(tmp_path: Path) -> None:
    all_names = set(tool_registry.get_all_tool_names())
    assert "music_control" in all_names
    assert "music_library" in all_names

    # music_control & music_library are now always in core; fetch_url and run_shell are NOT
    core_tools = tool_registry.get_tools_for_packs(
        ["core"],
        persona_tools=[
            "search_tools", "memory_query", "web_search", "fetch_url",
            "eval_math", "music_control", "music_library", "run_shell", "grep_files",
        ],
    )
    assert "music_control" in core_tools
    assert "music_library" in core_tools
    assert "fetch_url" not in core_tools
    assert "run_shell" not in core_tools
    assert "grep_files" not in core_tools

    # fetch_url is in 'web' pack (activated on URLs)
    packs_url = tool_registry.resolve_active_tool_packs(
        "fetch https://example.com/article",
        prompt_type="conversational",
        persona_tools=["fetch_url"],
    )
    assert "web" in packs_url

    # grep_files is in 'grep' pack (not injected into general fs_read)
    packs_files = tool_registry.resolve_active_tool_packs(
        "you found the file but didn't play the file",
        prompt_type="conversational",
        persona_tools=["find_files", "grep_files", "run_shell", "music_control"],
    )
    assert "core" in packs_files
    assert "grep" not in packs_files
    assert "shell" not in packs_files

    # run_shell is strictly gated by explicit command/execute/shell script keywords
    packs_shell = tool_registry.resolve_active_tool_packs(
        "run command ls -la",
        prompt_type="conversational",
        persona_tools=["run_shell"],
    )
    assert "shell" in packs_shell
    packs_shell2 = tool_registry.resolve_active_tool_packs(
        "execute this shell script",
        prompt_type="conversational",
        persona_tools=["run_shell"],
    )
    assert "shell" in packs_shell2

    # find_files returns .flac files cleanly
    from tools.search_ops import find_files
    flac_file = tmp_path / "Anuv Jain - Gul.flac"
    flac_file.write_bytes(b"fLaC\x00\x00\x00\x22")
    ff_res = find_files("*.flac", root=str(tmp_path))
    assert any(m.endswith("Anuv Jain - Gul.flac") for m in ff_res.get("matches", []))

    # search_tools discovery
    st = search_tools("play music")
    assert st["ok"] is True
    found_names = {t["name"] for t in st["tools"]}
    assert "music_control" in found_names

    # Parameter alias coercion
    eff_name, coerced, err = tool_registry.validate_and_coerce_call(
        "music_control", {"cmd": "play", "song": "Anupam Roy"}
    )
    assert err is None, err
    assert eff_name == "music_control"
    assert coerced is not None
    assert coerced["action"] == "play"
    assert coerced["query"] == "Anupam Roy"

    eff_lib, coerced_lib, err_lib = tool_registry.validate_and_coerce_call(
        "music_library", {"action": "add_dir", "path": "/mnt/executive/Music"}
    )
    assert err_lib is None, err_lib
    assert eff_lib == "music_library"
    assert coerced_lib is not None
    assert coerced_lib["query"] == "/mnt/executive/Music"

    # Prompt mentioning music on another drive activates core + fs_read
    packs_drive = tool_registry.resolve_active_tool_packs(
        "my music is on the executive drive",
        prompt_type="conversational",
        persona_tools=["music_control", "music_library", "find_files", "list_directory"],
    )
    assert "core" in packs_drive
    assert "fs_read" in packs_drive

    # Persona JSON files include both tools
    for persona_file in ("default.json", "file_ops.json"):
        data = json.loads((OSIA_ROOT / "personas" / persona_file).read_text(encoding="utf-8"))
        assert "music_control" in data["tools"]
        assert "music_library" in data["tools"]


def test_persistent_music_dirs_and_empty_hint(tmp_path: Path) -> None:
    drive_a = tmp_path / "ExecutiveDrive" / "Songs"
    drive_b = tmp_path / "BackupDrive" / "Acoustic"
    _write_dummy_wav(drive_a / "Anupam Roy - Ekhon Onek Raat.wav")
    _write_dummy_wav(drive_b / "Arijit Singh - Tum Hi Ho.wav")

    db_path = tmp_path / "music_index.db"
    idx = MusicLibraryIndex(db_path=db_path)

    with patch("tools.music_ops.get_default_music_dirs", return_value=[]):
        # Empty library gives actionable hint on play
        with patch.object(music_ops, "_library_index", idx):
            empty_res = music_control("play", query="Anupam Roy")
            assert empty_res["ok"] is False
            assert empty_res["indexed_tracks"] == 0
            assert "add_dir" in empty_res.get("hint", "")

        # AI saves drive_a persistently
        r_add = idx.add_music_dir(str(drive_a))
        assert r_add["ok"] is True
        assert r_add["indexed_tracks"] == 1

        # Add second folder
        r_add2 = idx.add_music_dir(str(drive_b))
        assert r_add2["ok"] is True
        assert r_add2["indexed_tracks"] == 2

        # Fresh instance (simulating backend restart) remembers both folders automatically
        idx_restarted = MusicLibraryIndex(db_path=db_path)
        listed = idx_restarted.list_music_dirs()
        assert len(listed["saved_dirs"]) == 2
        assert idx_restarted.search("Ekhon Onek Raat")["total"] == 1
        assert idx_restarted.search("Tum Hi Ho")["total"] == 1

        # set_dir replaces saved dirs with only drive_b
        r_set = idx_restarted.add_music_dir(str(drive_b), replace=True)
        assert r_set["ok"] is True
        assert r_set["action"] == "set_dir"
        assert r_set["indexed_tracks"] == 1
        assert idx_restarted.search("Ekhon Onek Raat")["total"] == 0
        assert idx_restarted.search("Tum Hi Ho")["total"] == 1

        # remove_dir removes drive_b cleanly
        r_rem = idx_restarted.remove_music_dir(str(drive_b))
        assert r_rem["ok"] is True
        assert r_rem["indexed_tracks"] == 0


def test_music_control_batch_enqueue_without_interrupting(tmp_path: Path) -> None:
    music_root = tmp_path / "Music"
    s1 = music_root / "Anuv Jain - Antariksh.wav"
    s2 = music_root / "Anuv Jain - Gul.wav"
    s3 = music_root / "Anuv Jain - Baarishein.wav"
    for p in (s1, s2, s3):
        _write_dummy_wav(p)

    idx = MusicLibraryIndex(db_path=tmp_path / "music_index.db", music_dirs=[music_root])
    idx.ensure_fresh(force=True)

    srv = _MockVLCRCServer()
    try:
        client = VLCClient(host="127.0.0.1", port=srv.port)
        with patch.object(music_ops, "_vlc_client", client), patch.object(music_ops, "_library_index", idx):
            # 1) Single artist play call queues ALL 3 tracks atomically
            res = music_control("play", query="Anuv Jain")
            assert res["ok"] is True
            assert res["count"] == 3
            assert len(res["tracks"]) == 3
            assert len(srv.queue) == 3

            # 2) Batch list enqueue appends without sending 'add' (never interrupts current track)
            s4 = music_root / "Anuv Jain - Alag Aasmaan.wav"
            s5 = music_root / "Anuv Jain - Husn.wav"
            _write_dummy_wav(s4)
            _write_dummy_wav(s5)
            srv.commands.clear()

            res_enq = music_control("enqueue", query=[str(s4), str(s5)])
            assert res_enq["ok"] is True
            assert res_enq["count"] == 2
            assert not any(c.startswith("add ") for c in srv.commands)
            assert sum(1 for c in srv.commands if c.startswith("enqueue ")) == 2
            assert len(srv.queue) == 5
    finally:
        srv.close()


def test_unmounted_drive_preserved_and_genre_mood_search(tmp_path: Path) -> None:
    ext_drive = tmp_path / "ExecutiveDrive" / "Music_Osia"
    _write_dummy_wav(ext_drive / "Indie India" / "Anuv Jain - Gul.wav")
    _write_dummy_wav(ext_drive / "Pop Hits" / "Dua Lipa - Levitating.wav")

    db_path = tmp_path / "music_index.db"
    idx = MusicLibraryIndex(db_path=db_path)

    with patch("tools.music_ops.get_default_music_dirs", return_value=[]):
        add_res = idx.add_music_dir(str(ext_drive))
        assert add_res["ok"] is True
        assert add_res["indexed_tracks"] == 2

        # Genre/mood search ("play some pop songs" / "chill vibes")
        s_pop = idx.search("some pop songs")
        assert s_pop["total"] >= 1
        assert any("Levitating" in t["title"] for t in s_pop["tracks"])

        s_chill = idx.search("chill vibes")
        assert s_chill["match_type"] == "mood_genre"
        assert s_chill["total"] >= 1

        # Simulate reboot where external drive is temporarily unmounted (rename dir)
        unmounted_tmp = tmp_path / "ExecutiveDrive_UNMOUNTED"
        (tmp_path / "ExecutiveDrive").rename(unmounted_tmp)
        try:
            idx_reboot = MusicLibraryIndex(db_path=db_path)
            boot_res = idx_reboot.ensure_fresh(force=False)
            # Tracks MUST NOT be wiped when drive is offline!
            assert boot_res["indexed_tracks"] == 2
            assert str(ext_drive.resolve()) in boot_res["offline_dirs"]
        finally:
            unmounted_tmp.rename(tmp_path / "ExecutiveDrive")


def test_list_tracks_compact_catalog_and_heuristics(tmp_path: Path) -> None:
    root = tmp_path / "Music_Osia"
    _write_dummy_wav(root / "Mixed language" / "Anupam Roy - Amake Amar Moto (Bengali).wav")
    _write_dummy_wav(root / "Pop Hits" / "Dua Lipa - Levitating.wav")
    _write_dummy_wav(root / "Indie Acoustic" / "Anuv Jain - Gul.wav")

    idx = MusicLibraryIndex(db_path=tmp_path / "music_index.db", music_dirs=[root])
    idx.ensure_fresh(force=True)

    # Heuristics inferred bengali, pop (NOT rock!), and indie
    s_bn = idx.search("bengali")
    assert s_bn["total"] == 1
    assert s_bn["tracks"][0]["language"] == "bengali"

    s_pop = idx.search("pop")
    assert any(t["genre"] == "pop" and "Levitating" in t["title"] for t in s_pop["tracks"])

    # Compact catalog browsing (all + filtered by folder)
    with patch.object(music_ops, "_library_index", idx):
        cat_all = music_library("list_tracks")
        assert cat_all["ok"] is True
        assert cat_all["returned"] == 3
        assert set(cat_all["by_folder"].keys()) == {"Mixed language", "Pop Hits", "Indie Acoustic"}

        cat_mixed = music_library("list_tracks", query="Mixed language")
        assert cat_mixed["ok"] is True
        assert cat_mixed["returned"] == 1
        assert "Anupam Roy - Amake Amar Moto (Bengali)" in cat_mixed["by_folder"]["Mixed language"][0]

        # Zero-hit play returns list_tracks curation hint
        miss = music_control("play", query="nonexistent_xylophone_jazz")
        assert miss["ok"] is False
        assert "list_tracks" in miss.get("hint", "")


class _MockOldRCVLCServer(_MockVLCRCServer):
    """Simulates real Linux VLC 3.x oldrc quirks while paused:
    - `status` replies "Type 'pause' to continue."
    - `is_playing` still replies "1"
    - `play` / `stop` / `next` / `prev` are ignored with "Type 'pause' to continue."
    - `pause` toggles paused <-> playing.
    """

    def _dispatch(self, cmd: str) -> str:
        low = cmd.lower()
        if low == "is_playing":
            return "1" if self.state in ("playing", "paused") else "0"
        if self.state == "paused":
            if low == "pause":
                self.state = "playing"
                return "pause: returned 0 (no error)\nstatus change: ( play state: 2 ): Play"
            if low in ("status", "play", "stop", "next", "prev"):
                return f"Type 'pause' to continue.\n{low}: returned 0 (no error)"
        if low == "status" and self.state == "playing":
            return (
                f"status change: ( new input: {self.current_uri} )\n"
                f"status change: ( audio volume: {self.volume} )\n"
                "status change: ( play state: 3 )\n"
                "status: returned 0 (no error)"
            )
        return super()._dispatch(cmd)


def test_vlc_oldrc_paused_status_and_resume(tmp_path: Path) -> None:
    srv = _MockOldRCVLCServer()
    try:
        client = VLCClient(host="127.0.0.1", port=srv.port)
        song = tmp_path / "Bawra Mann.wav"
        _write_dummy_wav(song)

        assert client.play_tracks([str(song)], clear_queue=True)["ok"] is True
        assert client.get_status()["state"] == "playing"

        # Pause and verify get_status() detects paused even though is_playing == 1
        assert client.pause()["state"] == "paused"
        assert srv.state == "paused"
        assert client.get_status()["state"] == "paused"

        # Second pause must stay paused (idempotent)
        p2 = client.pause()
        assert p2["state"] == "paused"
        assert srv.state == "paused"

        # Resume must send 'pause' (not 'play') so VLC oldrc actually unpauses
        r = client.resume()
        assert r["ok"] is True
        assert r["state"] == "playing"
        assert srv.state == "playing"
        assert client.get_status()["state"] == "playing"

        # Stop from paused must unpause + stop cleanly
        assert client.pause()["state"] == "paused"
        assert srv.state == "paused"
        assert client.stop()["state"] == "stopped"
        assert srv.state == "stopped"
    finally:
        srv.close()





