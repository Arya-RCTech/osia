"""Portable system & GPU hardware telemetry + rolling TTFT tracker.

Designed to work across Linux machines (AMD via kernel DRM/hwmon sysfs, NVIDIA
via pynvml or nvidia-smi, Intel via DRM/hwmon sysfs) and gracefully degrade on
macOS/Windows via psutil without hardcoding device paths or crashing when a
sensor is absent.
"""

from __future__ import annotations

import glob
import os
import platform
import shutil
import subprocess
import threading
from collections import deque
from typing import Any

try:
    import psutil  # type: ignore[import-untyped]
except Exception:  # pragma: no cover
    psutil = None  # type: ignore[assignment]


_BYTES_PER_GIB = 1024.0 ** 3


class HardwareMonitor:
    """Collects live CPU, RAM, GPU (util, VRAM, hotspot temp), and mean TTFT."""

    def __init__(self, ttft_window: int = 25) -> None:
        self._lock = threading.Lock()
        self._ttft_samples: deque[float] = deque(maxlen=ttft_window)
        self._last_ttft_ms: float | None = None
        self._prev_proc_stat: tuple[int, int] | None = None
        self._nvidia_smi_path: str | None = shutil.which("nvidia-smi")

        # Prime psutil.cpu_percent so the first real poll is non-blocking and accurate.
        if psutil is not None:
            try:
                psutil.cpu_percent(interval=None)
            except Exception:
                pass
        elif platform.system() == "Linux":
            self._read_linux_cpu_percent()

    # ── TTFT Tracking ────────────────────────────────────────────────────────

    def record_ttft(self, ttft_ms: float) -> None:
        """Record a single turn's Time-To-First-Token in milliseconds."""
        if ttft_ms < 0:
            return
        with self._lock:
            self._ttft_samples.append(ttft_ms)
            self._last_ttft_ms = ttft_ms

    def get_ttft_stats(self) -> dict[str, Any]:
        with self._lock:
            count = len(self._ttft_samples)
            mean_ms = round(sum(self._ttft_samples) / count, 1) if count else None
            last_ms = round(self._last_ttft_ms, 1) if self._last_ttft_ms is not None else None
        return {
            "mean_ttft_ms": mean_ms,
            "last_ttft_ms": last_ms,
            "ttft_samples": count,
        }

    # ── CPU & RAM ────────────────────────────────────────────────────────────

    def _read_linux_cpu_percent(self) -> float | None:
        """Fallback CPU % reader using /proc/stat deltas (no external deps)."""
        try:
            with open("/proc/stat", "r", encoding="utf-8") as f:
                line = f.readline()
            parts = line.split()
            if not parts or parts[0] != "cpu":
                return None
            values = [int(x) for x in parts[1:]]
            idle = values[3] + (values[4] if len(values) > 4 else 0)
            total = sum(values)
            prev = self._prev_proc_stat
            self._prev_proc_stat = (idle, total)
            if prev is None:
                return None
            delta_total = total - prev[1]
            delta_idle = idle - prev[0]
            if delta_total <= 0:
                return None
            return round(max(0.0, min(100.0, 100.0 * (1.0 - delta_idle / delta_total))), 1)
        except Exception:
            return None

    def _read_cpu_percent(self) -> float | None:
        if psutil is not None:
            try:
                return round(float(psutil.cpu_percent(interval=None)), 1)
            except Exception:
                pass
        if platform.system() == "Linux":
            return self._read_linux_cpu_percent()
        return None

    def _read_ram(self) -> dict[str, float | None]:
        if psutil is not None:
            try:
                vm = psutil.virtual_memory()
                return {
                    "ram_used_gb": round(vm.used / _BYTES_PER_GIB, 2),
                    "ram_total_gb": round(vm.total / _BYTES_PER_GIB, 2),
                    "ram_percent": round(float(vm.percent), 1),
                }
            except Exception:
                pass
        if platform.system() == "Linux":
            try:
                meminfo: dict[str, int] = {}
                with open("/proc/meminfo", "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) >= 2:
                            meminfo[parts[0].rstrip(":")] = int(parts[1]) * 1024
                total = meminfo.get("MemTotal")
                avail = meminfo.get("MemAvailable", meminfo.get("MemFree"))
                if total and avail is not None and total > 0:
                    used = max(0, total - avail)
                    return {
                        "ram_used_gb": round(used / _BYTES_PER_GIB, 2),
                        "ram_total_gb": round(total / _BYTES_PER_GIB, 2),
                        "ram_percent": round(100.0 * used / total, 1),
                    }
            except Exception:
                pass
        return {"ram_used_gb": None, "ram_total_gb": None, "ram_percent": None}

    # ── GPU Discovery & Sensors ──────────────────────────────────────────────

    @staticmethod
    def _read_text(path: str) -> str | None:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception:
            return None

    @classmethod
    def _read_int(cls, path: str) -> int | None:
        raw = cls._read_text(path)
        if raw is None:
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    @classmethod
    def _read_hwmon_hotspot_temp(cls, device_dir: str) -> float | None:
        """Find GPU hotspot/junction temp (or fallback to edge/first sensor) in °C."""
        hwmon_dirs = sorted(glob.glob(os.path.join(device_dir, "hwmon", "hwmon*")))
        best_priority = 99
        best_temp: float | None = None

        for hdir in hwmon_dirs:
            for input_path in sorted(glob.glob(os.path.join(hdir, "temp*_input"))):
                raw_val = cls._read_int(input_path)
                if raw_val is None or raw_val <= 0:
                    continue
                temp_c = round(raw_val / 1000.0, 1)
                label_path = input_path.replace("_input", "_label")
                label = (cls._read_text(label_path) or "").lower()

                if "hotspot" in label or "junction" in label:
                    priority = 0
                elif "edge" in label or "gpu" in label or "package" in label:
                    priority = 1
                else:
                    priority = 2

                if priority < best_priority:
                    best_priority = priority
                    best_temp = temp_c
                    if priority == 0:
                        return best_temp
        return best_temp

    @classmethod
    def _read_linux_sysfs_gpu(cls) -> dict[str, Any] | None:
        """Scan Linux /sys/class/drm/card*/device for AMD (amdgpu) or Intel GPUs."""
        card_dirs = sorted(glob.glob("/sys/class/drm/card[0-9]*/device"))
        candidates: list[tuple[int, dict[str, Any]]] = []

        for dev_dir in card_dirs:
            driver_link = os.path.join(dev_dir, "driver")
            driver = os.path.basename(os.path.realpath(driver_link)) if os.path.exists(driver_link) else ""

            vram_total = cls._read_int(os.path.join(dev_dir, "mem_info_vram_total"))
            vram_used = cls._read_int(os.path.join(dev_dir, "mem_info_vram_used"))
            gpu_busy = cls._read_int(os.path.join(dev_dir, "gpu_busy_percent"))
            temp_c = cls._read_hwmon_hotspot_temp(dev_dir)

            if vram_total is None and gpu_busy is None and temp_c is None:
                continue

            vram_total_gb = round(vram_total / _BYTES_PER_GIB, 2) if vram_total and vram_total > 0 else None
            vram_used_gb = round(vram_used / _BYTES_PER_GIB, 2) if vram_used is not None else None
            vram_pct = (
                round(100.0 * vram_used / vram_total, 1)
                if (vram_used is not None and vram_total and vram_total > 0)
                else None
            )

            # Prefer discrete GPUs with larger VRAM (e.g., dGPU over iGPU).
            score = vram_total or 0
            if driver == "amdgpu":
                score += 1

            candidates.append(
                (
                    score,
                    {
                        "gpu_vendor": driver or "drm",
                        "gpu_util_percent": float(gpu_busy) if gpu_busy is not None else None,
                        "gpu_vram_used_gb": vram_used_gb,
                        "gpu_vram_total_gb": vram_total_gb,
                        "gpu_vram_percent": vram_pct,
                        "gpu_hotspot_temp_c": temp_c,
                    },
                )
            )

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]

    def _read_nvidia_gpu(self) -> dict[str, Any] | None:
        """Query NVIDIA GPU via pynvml if available, otherwise nvidia-smi CLI."""
        try:
            import pynvml  # type: ignore[import-not-found]

            pynvml.nvmlInit()
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                total_gb = round(mem.total / _BYTES_PER_GIB, 2) if mem.total else None
                used_gb = round(mem.used / _BYTES_PER_GIB, 2)
                pct = round(100.0 * mem.used / mem.total, 1) if mem.total else None
                return {
                    "gpu_vendor": "nvidia",
                    "gpu_util_percent": float(util.gpu),
                    "gpu_vram_used_gb": used_gb,
                    "gpu_vram_total_gb": total_gb,
                    "gpu_vram_percent": pct,
                    "gpu_hotspot_temp_c": float(temp),
                }
            finally:
                pynvml.nvmlShutdown()
        except Exception:
            pass

        if not self._nvidia_smi_path:
            return None

        try:
            out = subprocess.check_output(
                [
                    self._nvidia_smi_path,
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=1.5,
                stderr=subprocess.DEVNULL,
            ).strip()
            if not out:
                return None
            first_line = out.splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) < 4:
                return None
            util_pct = float(parts[0])
            used_mib = float(parts[1])
            total_mib = float(parts[2])
            temp_c = float(parts[3])
            used_gb = round(used_mib / 1024.0, 2)
            total_gb = round(total_mib / 1024.0, 2)
            vram_pct = round(100.0 * used_mib / total_mib, 1) if total_mib > 0 else None
            return {
                "gpu_vendor": "nvidia",
                "gpu_util_percent": util_pct,
                "gpu_vram_used_gb": used_gb,
                "gpu_vram_total_gb": total_gb,
                "gpu_vram_percent": vram_pct,
                "gpu_hotspot_temp_c": temp_c,
            }
        except Exception:
            return None

    def _read_gpu(self) -> dict[str, Any]:
        # On Linux, prefer direct sysfs (fast, zero subprocess overhead) for AMD/Intel,
        # then fall back to NVIDIA pynvml / nvidia-smi.
        if platform.system() == "Linux":
            sysfs_gpu = self._read_linux_sysfs_gpu()
            if sysfs_gpu is not None:
                return sysfs_gpu
        nv_gpu = self._read_nvidia_gpu()
        if nv_gpu is not None:
            return nv_gpu
        return {
            "gpu_vendor": None,
            "gpu_util_percent": None,
            "gpu_vram_used_gb": None,
            "gpu_vram_total_gb": None,
            "gpu_vram_percent": None,
            "gpu_hotspot_temp_c": None,
        }

    # ── Public Snapshot ──────────────────────────────────────────────────────

    def snapshot(self) -> dict[str, Any]:
        """Return a complete, JSON-serializable snapshot of system metrics."""
        ram = self._read_ram()
        gpu = self._read_gpu()
        ttft = self.get_ttft_stats()
        return {
            "cpu_percent": self._read_cpu_percent(),
            **ram,
            **gpu,
            **ttft,
        }


# Process-wide singleton used by api.py
hardware_monitor = HardwareMonitor()
