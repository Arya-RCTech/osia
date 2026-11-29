"""
test_08_file_ops_tools.py — Unit and integration tests for §2A File Operations,
global cross-partition search, and the safety confirmation gate.
"""

import os
from pathlib import Path
from typing import Any
import pytest

from tools.tool_registry import tool_registry
from tools.file_ops import (
    get_global_search_roots,
    list_directory,
    find_files,
    read_file,
    move_file,
    copy_file,
    rename_file,
    delete_file,
    create_directory,
    run_shell,
)
from tools.safety_gate import (
    format_tool_preview,
    create_pending_confirmation,
    wait_for_confirmation,
    wait_for_confirmation_sync,
)
from tools.api import confirm_tool, list_pending, ConfirmToolRequest, pending_tools


class TestToolRegistryRegistration:
    """Verifies all file_ops tools and get_time are registered with correct metadata."""

    def test_all_expected_tools_registered(self):
        registered = tool_registry.get_all_tool_names()
        expected = [
            "get_time",
            "list_directory",
            "find_files",
            "read_file",
            "move_file",
            "copy_file",
            "delete_file",
            "create_directory",
            "run_shell",
        ]
        for tool in expected:
            assert tool in registered, f"Tool '{tool}' not found in registry"
        assert tool_registry._tool_aliases.get("rename_file") == "move_file"

    def test_destructive_flags(self):
        destructive_tools = {"move_file", "rename_file", "delete_file", "run_shell"}
        safe_tools = {"get_time", "list_directory", "find_files", "read_file", "copy_file", "create_directory"}

        for tool in destructive_tools:
            assert tool_registry.is_destructive(tool) is True, f"{tool} should be destructive"

        for tool in safe_tools:
            assert tool_registry.is_destructive(tool) is False, f"{tool} should be safe"

    def test_get_schemas(self):
        schemas = tool_registry.get_schemas(["list_directory", "delete_file"])
        assert len(schemas) == 2
        names = [s["function"]["name"] for s in schemas]
        assert "list_directory" in names
        assert "delete_file" in names


class TestFileOperationsExecution:
    """Tests file operations execution on temporary files and directories."""

    def test_create_and_list_directory(self, tmp_path):
        sub_dir = tmp_path / "folder_a" / "nested"
        res = create_directory(str(sub_dir))
        assert res["ok"] is True
        assert sub_dir.exists()

        # Create files
        (tmp_path / "file1.txt").write_text("Hello 1")
        (tmp_path / "file2.log").write_text("Hello 2")
        (sub_dir / "nested_file.txt").write_text("Hello Nested")

        # Flat listing
        flat = list_directory(str(tmp_path), recursive=False)
        assert "file1.txt" in flat["files"]
        assert "file2.log" in flat["files"]
        assert "folder_a" in flat["dirs"]
        assert flat["file_count"] == 2
        assert flat["dir_count"] == 1

        # Recursive listing
        rec = list_directory(str(tmp_path), recursive=True)
        assert any("nested_file.txt" in f for f in rec["files"])
        assert rec.get("truncated") is False
        assert rec["file_count"] >= 3
        assert rec["dir_count"] >= 2

    def test_read_file(self, tmp_path):
        test_file = tmp_path / "sample.txt"
        lines_content = "\n".join(f"Line {i}" for i in range(1, 11)) + "\n"
        test_file.write_text(lines_content, encoding="utf-8")

        # Full read
        full_res = read_file(str(test_file))
        assert full_res["content"] == lines_content
        assert full_res["size"] == len(lines_content.encode("utf-8"))
        assert full_res["truncated"] is False

        # Line range [3, 5] (1-indexed inclusive)
        range_res = read_file(str(test_file), lines=[3, 5])
        expected_range = "Line 3\nLine 4\nLine 5\n"
        assert range_res["content"] == expected_range

        # Nonexistent file
        err_res = read_file(str(tmp_path / "nonexistent.txt"))
        assert "error" in err_res

    def test_copy_file_and_directory(self, tmp_path):
        src_file = tmp_path / "original.txt"
        src_file.write_text("Original Data")

        dst_file = tmp_path / "copied.txt"
        res = copy_file(str(src_file), str(dst_file))
        assert res["ok"] is True
        assert dst_file.exists()
        assert dst_file.read_text() == "Original Data"
        assert src_file.exists()

        # Copy directory
        src_dir = tmp_path / "dir_src"
        src_dir.mkdir()
        (src_dir / "inside.txt").write_text("Inside")

        dst_dir = tmp_path / "dir_dst"
        res_dir = copy_file(str(src_dir), str(dst_dir))
        assert res_dir["ok"] is True
        assert (dst_dir / "inside.txt").exists()

    def test_rename_file(self, tmp_path):
        f = tmp_path / "old_name.txt"
        f.write_text("Content")

        # Rename with simple name
        res = rename_file(str(f), "new_name.txt")
        assert res["ok"] is True
        assert not f.exists()
        assert (tmp_path / "new_name.txt").exists()

    def test_move_file(self, tmp_path):
        f = tmp_path / "to_move.txt"
        f.write_text("Moving")

        target_dir = tmp_path / "dest_folder"
        target_dir.mkdir()

        res = move_file(str(f), str(target_dir))
        assert res["ok"] is True
        assert not f.exists()
        assert (target_dir / "to_move.txt").exists()

    def test_delete_file_and_directory(self, tmp_path):
        f = tmp_path / "to_delete.txt"
        f.write_text("Bye")
        res = delete_file(str(f))
        assert res["ok"] is True
        assert not f.exists()

        d = tmp_path / "to_delete_dir"
        d.mkdir()
        (d / "item.txt").write_text("Item")
        res_d = delete_file(str(d))
        assert res_d["ok"] is True
        assert not d.exists()

    def test_run_shell(self):
        res = run_shell("echo 'hello from shell'")
        assert res["code"] == 0
        assert "hello from shell" in res["stdout"]

        # Failure code
        fail_res = run_shell("exit 7")
        assert fail_res["code"] == 7


class TestFindFilesAndGlobalRoots:
    """Tests file search capabilities and global search root discovery."""

    def test_find_files_specific_root(self, tmp_path):
        (tmp_path / "alpha_doc.txt").write_text("A")
        (tmp_path / "beta_doc.pdf").write_text("B")
        (tmp_path / "gamma.py").write_text("C")
        sub = tmp_path / "subfolder"
        sub.mkdir()
        (sub / "delta_doc.txt").write_text("D")

        # Wildcard pattern
        res_wc = find_files(pattern="*doc*", root=str(tmp_path), max_results=10)
        assert len(res_wc["matches"]) == 3
        basenames = [os.path.basename(m) for m in res_wc["matches"]]
        assert "alpha_doc.txt" in basenames
        assert "beta_doc.pdf" in basenames
        assert "delta_doc.txt" in basenames

        # Substring pattern (no wildcards provided)
        res_sub = find_files(pattern="gamma", root=str(tmp_path), max_results=10)
        assert len(res_sub["matches"]) == 1
        assert os.path.basename(res_sub["matches"][0]) == "gamma.py"

    def test_get_global_search_roots(self):
        roots = get_global_search_roots()
        home = str(Path.home().resolve())
        assert home in roots
        for r in roots:
            assert os.path.exists(r)
            assert os.path.isdir(r)

        # Ensure no nested duplicates (e.g. [/home/user, /home/user/subdir])
        for i, r1 in enumerate(roots):
            for j, r2 in enumerate(roots):
                if i != j:
                    assert not r2.startswith(r1.rstrip(os.sep) + os.sep), (
                        f"Root {r2} is a child of {r1} and should have been deduplicated."
                    )

    def test_find_files_multi_pattern(self, tmp_path):
        (tmp_path / "report_2025.txt").write_text("A")
        (tmp_path / "invoice_99.pdf").write_text("B")
        (tmp_path / "notes.md").write_text("C")

        # Test pipe-separated pattern
        res_pipe = find_files(pattern="report | invoice", root=str(tmp_path), max_results=10)
        assert len(res_pipe["matches"]) == 2
        names = [os.path.basename(m) for m in res_pipe["matches"]]
        assert "report_2025.txt" in names
        assert "invoice_99.pdf" in names

        # Test slash-with-spaces pattern
        res_slash = find_files(pattern="report / invoice", root=str(tmp_path), max_results=10)
        assert len(res_slash["matches"]) == 2

    def test_find_files_initials_fallback_and_dir_details(self, tmp_path):
        ud_dir = tmp_path / "UD everything"
        ud_dir.mkdir()
        (ud_dir / "flight_info.txt").write_text("Info")
        (ud_dir / "tickets.pdf").write_text("Tickets")
        sub = ud_dir / "archive"
        sub.mkdir()
        (sub / "old.txt").write_text("Old")

        # Query using multi-word phrase "unarrived departures"
        # Since exact name doesn't exist, initials "ud" fallback matches "UD everything"
        res = find_files(pattern="unarrived departures", root=str(tmp_path), max_results=10)
        assert len(res["matches"]) >= 1
        assert any("UD everything" in m for m in res["matches"])
        assert "note" in res
        assert "directory_details" in res
        ud_path = str(ud_dir)
        assert ud_path in res["directory_details"]
        details = res["directory_details"][ud_path]
        assert details["files"] == 2
        assert details["dirs"] == 1

    def test_get_unmounted_partitions(self):
        from tools.file_ops import get_unmounted_partitions
        unmounted = get_unmounted_partitions()
        assert isinstance(unmounted, list)
        for p in unmounted:
            assert "name" in p

    def test_find_files_global(self):
        res = find_files(pattern="Project_OSIA", root="global", max_results=5)
        assert isinstance(res["matches"], list)
        assert isinstance(res["searched_roots"], list)
        assert len(res["searched_roots"]) >= 1


class TestSafetyGateAndConfirmApi:
    """Tests safety previews, pending confirmation registration, and API confirmation flow."""

    def test_format_tool_preview(self):
        shell_p = format_tool_preview("run_shell", {"command": "ls -la"})
        assert "Execute shell command:\n$ ls -la" in shell_p

        del_p = format_tool_preview("delete_file", {"path": "/tmp/test.txt"})
        assert "/tmp/test.txt" in del_p

        move_p = format_tool_preview("move_file", {"src": "a.txt", "dst": "b.txt"})
        assert "From: a.txt" in move_p
        assert "To:   b.txt" in move_p

        rename_p = format_tool_preview("rename_file", {"path": "old.txt", "new_name": "new.txt"})
        assert "old.txt" in rename_p
        assert "new.txt" in rename_p

    def test_confirmation_approval_flow_sync(self):
        conf = create_pending_confirmation("delete_file", {"path": "/tmp/dummy.txt"})
        task_id = conf["task_id"]

        assert task_id in pending_tools
        assert pending_tools[task_id]["status"] == "pending"

        # Confirm via endpoint function
        api_res = confirm_tool(ConfirmToolRequest(task_id=task_id, action="approve"))
        assert api_res["action"] == "approve"

        decision = wait_for_confirmation_sync(task_id, timeout=1.0)
        assert decision == "approve"

    @pytest.mark.asyncio
    async def test_confirmation_denial_flow_async(self):
        conf = create_pending_confirmation("run_shell", {"command": "rm -rf /"})
        task_id = conf["task_id"]

        confirm_tool(ConfirmToolRequest(task_id=task_id, action="deny"))
        decision = await wait_for_confirmation(task_id, timeout=1.0)
        assert decision == "deny"

    def test_confirmation_timeout(self):
        conf = create_pending_confirmation("run_shell", {"command": "echo test"})
        task_id = conf["task_id"]

        decision = wait_for_confirmation_sync(task_id, timeout=0.05)
        assert decision == "timeout"

    def test_list_pending_excludes_event(self):
        conf = create_pending_confirmation("move_file", {"src": "1.txt", "dst": "2.txt"})
        pending_list = list_pending()

        for item in pending_list:
            assert "_event" not in item
            assert "task_id" in item
            assert "name" in item


class TestKoboldCppToolCallBuffering:
    """Verifies that multi-chunk OpenAI/KoboldCpp tool call deltas are properly buffered."""

    def test_multi_chunk_tool_calls_reassembly(self):
        # Emulate the exact 2 chunks from user logs
        chunk1: dict[str, Any] = {"index": 0, "id": "call_47803", "type": "function", "function": {"name": "find_files", "arguments": ""}}
        chunk2: dict[str, Any] = {"index": 0, "function": {"arguments": "{\"pattern\": \"unarrived departures\", \"root\": \"global\"}"}}

        tool_calls_buffer: dict[int, dict[str, Any]] = {}
        for tc in [chunk1, chunk2]:
            idx = int(tc.get("index", 0))
            fn: dict[str, Any] = tc.get("function") or {}
            if idx not in tool_calls_buffer:
                tool_calls_buffer[idx] = {
                    "id": tc.get("id"),
                    "type": "function",
                    "name": fn.get("name", ""),
                    "arguments": fn.get("arguments", ""),
                }
            else:
                if tc.get("id") and not tool_calls_buffer[idx]["id"]:
                    tool_calls_buffer[idx]["id"] = tc["id"]
                if fn.get("name"):
                    tool_calls_buffer[idx]["name"] += fn["name"]
                if fn.get("arguments"):
                    tool_calls_buffer[idx]["arguments"] += fn["arguments"]

        assert 0 in tool_calls_buffer
        entry = tool_calls_buffer[0]
        assert entry["id"] == "call_47803"
        assert entry["name"] == "find_files"
        import json
        args = json.loads(entry["arguments"])
        assert args["pattern"] == "unarrived departures"


class TestMultiFormatReadFile:
    """Verifies that read_file handles PDFs (with document_engine & caching) and images (PIL)."""

    def test_read_file_pdf_conversion_and_caching(self, tmp_path):
        import pymupdf
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text(
            (50, 72),
            "The Crow Poem on Page 1\n"
            "A crow sat on a branch looking down at the ground.\n"
            "It was a dark and stormy night and the wind was blowing fiercely across the fields.\n"
        )
        p2 = doc.new_page()
        p2.insert_text(
            (50, 72),
            "Second Page Content\n"
            "The crow flew away into the evening sky and disappeared among the clouds.\n"
        )
        pdf_path = tmp_path / "crow_poem.pdf"
        doc.save(str(pdf_path))
        doc.close()

        # 1. First read — Cache MISS, conversion via document_engine
        res1 = read_file(str(pdf_path))
        assert "error" not in res1, f"read_file failed: {res1.get('error')}"
        assert res1["cached"] is False
        assert "converted_markdown_path" in res1
        assert os.path.exists(res1["converted_markdown_path"])
        assert "Crow Poem" in res1["content"]
        assert res1["total_lines"] > 0
        assert res1["truncated"] is False

        # 2. Second read — Cache HIT, reusing cached markdown
        res2 = read_file(str(pdf_path))
        assert "error" not in res2
        assert res2["cached"] is True
        assert res2["converted_markdown_path"] == res1["converted_markdown_path"]
        assert res2["content"] == res1["content"]

        # 3. Line range slicing [1, 3]
        res3 = read_file(str(pdf_path), lines=[1, 3])
        assert "error" not in res3
        lines_out = res3["content"].splitlines()
        assert len(lines_out) <= 3
        assert res3["total_lines"] == res1["total_lines"]

    def test_read_file_image_processing(self, tmp_path):
        from PIL import Image
        img = Image.new("RGBA", (200, 100), color=(255, 0, 0, 255))
        img_path = tmp_path / "red_box.png"
        img.save(str(img_path))

        res = read_file(str(img_path))
        assert "error" not in res, f"read_file image failed: {res.get('error')}"
        assert res["ok"] is True
        assert res["type"] == "image"
        assert res["width"] == 200
        assert res["height"] == 100
        assert "image_base64" in res
        assert len(res["image_base64"]) > 0
        assert "server_url" in res
        assert res["server_url"].startswith("/attachments/")
        assert res["approx_tokens"] == 560
        assert "red_box.png" in res["message"]

