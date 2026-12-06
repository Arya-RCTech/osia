"""Phase 1 & Phase 2 cross-platform Windows/Linux unit & hardware verification tests."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


class TestKoboldManagerCrossPlatform:
    def test_resolve_kobold_executable_windows_and_linux(self, tmp_path):
        import kobold_manager

        win_exe = tmp_path / "koboldcpp-nocuda.exe"
        win_exe.write_bytes(b"MZ")
        lin_exe = tmp_path / "koboldcpp-linux-x64-nocuda"
        lin_exe.write_bytes(b"\x7fELF")

        assert kobold_manager.resolve_kobold_executable(tmp_path, platform_str="win32") == win_exe
        assert kobold_manager.resolve_kobold_executable(tmp_path, platform_str="linux") == lin_exe

    def test_build_kobold_launch_cmd_windows_vs_linux(self):
        import kobold_manager
        from model_registry import registry

        cfg = registry.get("gemma-4-12b-qat")
        kdir = Path("Z:/Osia/koboldcpp")

        win_cmd = kobold_manager.build_kobold_launch_cmd(
            "gemma-4-12b-qat",
            kdir / "koboldcpp-nocuda.exe",
            kdir / cfg["gguf_filename"],
            kdir,
            cfg,
            platform_str="win32",
        )
        assert "--usevulkan" in win_cmd
        assert "--usedirectio" in win_cmd
        assert "--usemmap" not in win_cmd
        assert "--skiplauncher" in win_cmd
        assert "--singleinstance" in win_cmd
        assert "--host" in win_cmd

        lin_cmd = kobold_manager.build_kobold_launch_cmd(
            "gemma-4-12b-qat",
            Path("/tmp/koboldcpp-linux-x64-nocuda"),
            Path("/tmp/gemma-4-12B-QAT-Q4_K_XL.gguf"),
            Path("/tmp"),
            cfg,
            platform_str="linux",
        )
        assert "--skiplauncher" not in lin_cmd
        assert "--usedirectio" not in lin_cmd
        assert "--usemmap" not in lin_cmd
        assert "--host" not in lin_cmd

    def test_wake_gpu_clocks_noop_on_non_linux(self):
        import kobold_manager

        with patch.object(kobold_manager.sys, "platform", "win32"):
            with patch("kobold_manager.subprocess.run") as mock_run:
                kobold_manager.wake_gpu_clocks("high")
                mock_run.assert_not_called()

    def test_suspend_gpu_models_for_task(self):
        import kobold_manager

        with patch.object(kobold_manager, "is_port_in_use", side_effect=lambda p: p == 5001), \
             patch.object(kobold_manager, "shutdown_model") as mock_shutdown:
            suspended = kobold_manager.suspend_gpu_models_for_task("Unlimited-OCR v1")
            assert "gemma-4-12b-qat" in suspended
            mock_shutdown.assert_called_with("gemma-4-12b-qat")


class TestDocumentEngineUnlimitedOCRAndOffice:
    def test_strip_unlimited_ocr_grounding_tags(self):
        from document_engine import DocumentEngine

        raw = (
            "<|ref|>text<|/ref|><|det|>[[100, 120, 900, 200]]<|/det|>\n"
            "# Financial Report\n\n"
            "<|ref|>table<|/ref|><|det|>[[100, 220, 900, 500]]<|/det|>\n"
            "| Quarter | Revenue |\n| --- | --- |\n| Q1 | $12M |\n"
        )
        cleaned = DocumentEngine.strip_unlimited_ocr_grounding_tags(raw).strip()
        assert "<|det|>" not in cleaned
        assert "<|ref|>" not in cleaned
        assert "# Financial Report" in cleaned
        assert "| Q1 | $12M |" in cleaned

    def test_native_office_pptx_and_xlsx(self):
        from document_engine import document_engine
        from openpyxl import Workbook
        from pptx import Presentation

        # PPTX
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        assert slide.shapes.title is not None
        slide.shapes.title.text = "OSIA Roadmap"
        body_tf = getattr(slide.placeholders[1], "text_frame", None)
        assert body_tf is not None
        body_tf.text = "Cross-platform Windows + Linux"
        pptx_buf = io.BytesIO()
        prs.save(pptx_buf)

        res_pptx = document_engine.process_document(
            pptx_buf.getvalue(), "roadmap.pptx", "pptx", privacy_mode=True
        )
        assert res_pptx.parser_tier == "tier1_office"
        assert "OSIA Roadmap" in res_pptx.markdown
        assert "Cross-platform Windows + Linux" in res_pptx.markdown

        # XLSX
        wb = Workbook()
        ws = wb.active
        assert ws is not None
        ws.title = "Metrics"
        ws.append(["Model", "VRAM_GB"])
        ws.append(["Gemma 4 12B", 10.2])
        xlsx_buf = io.BytesIO()
        wb.save(xlsx_buf)

        res_xlsx = document_engine.process_document(
            xlsx_buf.getvalue(), "metrics.xlsx", "xlsx", privacy_mode=True
        )
        assert res_xlsx.parser_tier == "tier1_office"
        assert "## Sheet: Metrics" in res_xlsx.markdown
        assert "Gemma 4 12B" in res_xlsx.markdown


class TestWindowsHardwareMonitorAndCapabilities:
    def test_windows_dxgi_vram_and_capabilities(self):
        if sys.platform != "win32":
            pytest.skip("Windows DXGI test only runs on win32")
        from hardware_monitor import hardware_monitor
        import kobold_manager

        snap = hardware_monitor.snapshot()
        assert snap["ram_total_gb"] is not None and snap["ram_total_gb"] > 8.0
        assert snap["gpu_vendor"] == "amd"
        assert snap["gpu_vram_total_gb"] is not None and snap["gpu_vram_total_gb"] >= 11.5

        caps = kobold_manager.detect_system_capabilities()
        assert caps["os"] == "win32"
        assert caps["recommended_backend"] == "vulkan"
        assert caps["recommended_kobold_asset"] == "koboldcpp-nocuda.exe"
        assert caps["kobold_executable"] is not None

    def test_resume_suspended_gpu_models_reloads_primary_only(self, monkeypatch):
        import kobold_manager

        restarted: list[str] = []
        monkeypatch.setattr(kobold_manager, "start_model_async", lambda mid: restarted.append(mid))
        resumed = kobold_manager.resume_suspended_gpu_models(
            ["Unlimited-OCR", "Embedder", "gemma-4-12b-qat", "Ternary-Bonsai-2.5"],
            reason="ocr_complete",
        )
        assert resumed == ["gemma-4-12b-qat"]
        assert restarted == ["gemma-4-12b-qat"]


class TestPhase3ToolsAndPromptWindows:
    def test_grep_files_parses_windows_drive_colon_output(self, tmp_path, monkeypatch):
        from tools import search_ops

        sample = tmp_path / "sample.py"
        sample.write_text("alpha = 1\ntarget_token = 42\n", encoding="utf-8")

        fake_rg_out = f"{sample}:2:target_token = 42\n"
        monkeypatch.setattr(search_ops.shutil, "which", lambda name: "rg.exe" if name == "rg" else None)
        monkeypatch.setattr(
            search_ops,
            "run_cancellable_subprocess",
            lambda cmd, timeout=8.0: (0, fake_rg_out, "", False, False),
        )
        res = search_ops.grep_files("target_token", path=str(tmp_path))
        assert res["count"] == 1
        assert res["matches"][0]["file"] == str(sample)
        assert res["matches"][0]["line"] == 2
        assert "target_token = 42" in res["matches"][0]["text"]

    def test_global_search_roots_and_unmounted_partitions_windows(self):
        if sys.platform != "win32":
            pytest.skip("Windows-specific root discovery test")
        from tools.fs_common import NOISY_DIRS, get_global_search_roots, get_unmounted_partitions

        assert "Windows" in NOISY_DIRS and "AppData" in NOISY_DIRS
        roots = get_global_search_roots()
        assert str(Path.home().resolve()) in roots
        assert any(r.upper().startswith("Z:") for r in roots)
        assert get_unmounted_partitions() == []

    def test_batch_delete_files_protects_windows_roots(self):
        if os.name != "nt":
            pytest.skip("Windows-specific protected root test")
        from tools.delete_ops import batch_delete_files

        res = batch_delete_files([str(Path.home()), "C:\\"])
        assert res["ok"] is False
        assert res["deleted_count"] == 0
        assert any("protected directory" in e.lower() for e in res["errors"])

    def test_tool_registry_windows_paths_shell_and_backslashes(self):
        from tools.tool_registry import ToolRegistry

        reg = ToolRegistry()
        packs_read = reg.resolve_active_tool_packs(
            "check Z:\\Osia\\backend\\api.py", "chat", persona_tools=["read_file", "run_shell"]
        )
        assert "fs_read" in packs_read

        packs_shell = reg.resolve_active_tool_packs(
            "run a powershell script setup.ps1", "chat", persona_tools=["run_shell"]
        )
        assert "shell" in packs_shell

        parsed = reg._parse_gemma_args(r'{"path": "Z:\Osia\backend\api.py"}')
        assert parsed.get("path") == r"Z:\Osia\backend\api.py"

    def test_prompt_builder_static_env_line(self):
        import prompt_builder

        line = prompt_builder._STATIC_ENVIRONMENT_LINE
        assert line.startswith("Environment: ")
        if sys.platform == "win32":
            assert "Windows (win32)" in line
            assert "PowerShell" in line
