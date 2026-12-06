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

    @staticmethod
    def _read_windows_system_vram_used_bytes() -> int | None:
        """Read system-wide dedicated GPU VRAM usage (bytes) via Win32 PDH performance counters."""
        if platform.system() != "Windows":
            return None
        try:
            import ctypes
            from ctypes import wintypes

            pdh = ctypes.WinDLL("pdh.dll")
            PDH_FMT_LARGE = 0x00000400
            PDH_MORE_DATA = 0x800007D2

            class PDH_FMT_COUNTERVALUE(ctypes.Structure):
                _fields_ = [
                    ("CStatus", wintypes.DWORD),
                    ("largeValue", ctypes.c_longlong),
                ]

            class PDH_FMT_COUNTERVALUE_ITEM_W(ctypes.Structure):
                _fields_ = [
                    ("szName", wintypes.LPWSTR),
                    ("FmtValue", PDH_FMT_COUNTERVALUE),
                ]

            query = ctypes.c_void_p()
            if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
                return None
            try:
                counter = ctypes.c_void_p()
                path = r"\GPU Adapter Memory(*)\Dedicated Usage"
                if pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(counter)) != 0:
                    return None
                if pdh.PdhCollectQueryData(query) != 0:
                    return None
                buf_size = wintypes.DWORD(0)
                item_count = wintypes.DWORD(0)
                rc = pdh.PdhGetFormattedCounterArrayW(
                    counter, PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), None
                )
                if (rc & 0xFFFFFFFF) != PDH_MORE_DATA or buf_size.value == 0:
                    return None
                buf = (ctypes.c_byte * buf_size.value)()
                rc = pdh.PdhGetFormattedCounterArrayW(
                    counter, PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), buf
                )
                if rc != 0:
                    return None
                items = ctypes.cast(buf, ctypes.POINTER(PDH_FMT_COUNTERVALUE_ITEM_W))
                max_val = 0
                for i in range(item_count.value):
                    val = int(items[i].FmtValue.largeValue)
                    if val > max_val:
                        max_val = val
                return max_val
            finally:
                pdh.PdhCloseQuery(query)
        except Exception:
            return None

    @staticmethod
    def _read_windows_amd_adl() -> tuple[float | None, float | None]:
        """Query AMD Adrenalin ADL2 (atiadlxx.dll) for (gpu_util_percent, gpu_hotspot_temp_c)."""
        if platform.system() != "Windows":
            return None, None
        try:
            import ctypes

            adl = ctypes.WinDLL("atiadlxx.dll")
            alloc_type = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)
            alloc_refs: list[Any] = []

            def _adl_malloc(size: int) -> int:
                buf = ctypes.create_string_buffer(size)
                alloc_refs.append(buf)
                return ctypes.addressof(buf)

            alloc_cb = alloc_type(_adl_malloc)
            ctx = ctypes.c_void_p()
            if adl.ADL2_Main_Control_Create(alloc_cb, 1, ctypes.byref(ctx)) != 0 or not ctx:
                return None, None
            try:
                class AdapterInfo(ctypes.Structure):
                    _fields_ = [
                        ("iSize", ctypes.c_int), ("iAdapterIndex", ctypes.c_int),
                        ("strUDID", ctypes.c_char * 256), ("iBusNumber", ctypes.c_int),
                        ("iDeviceNumber", ctypes.c_int), ("iFunctionNumber", ctypes.c_int),
                        ("iVendorID", ctypes.c_int), ("strAdapterName", ctypes.c_char * 256),
                        ("strDisplayName", ctypes.c_char * 256), ("iPresent", ctypes.c_int),
                        ("iExist", ctypes.c_int), ("strDriverPath", ctypes.c_char * 256),
                        ("strDriverPathExt", ctypes.c_char * 256), ("strPNPString", ctypes.c_char * 256),
                        ("iOSDisplayIndex", ctypes.c_int),
                    ]

                class ADLPMLogDataOutput(ctypes.Structure):
                    _fields_ = [("size", ctypes.c_int), ("sensors", (ctypes.c_int * 2) * 256)]

                num = ctypes.c_int(0)
                if adl.ADL2_Adapter_NumberOfAdapters_Get(ctx, ctypes.byref(num)) != 0 or num.value <= 0:
                    return None, None
                arr = (AdapterInfo * num.value)()
                if adl.ADL2_Adapter_AdapterInfo_Get(ctx, arr, ctypes.sizeof(arr)) != 0:
                    return None, None

                for i in range(num.value):
                    if arr[i].iVendorID != 1002:
                        continue
                    out = ADLPMLogDataOutput()
                    if adl.ADL2_New_QueryPMLogData_Get(ctx, arr[i].iAdapterIndex, ctypes.byref(out)) == 0:
                        # ADL_PMLOG_INFO_ACTIVITY_GFX = 19, ADL_PMLOG_TEMPERATURE_HOTSPOT = 27
                        util_val = float(out.sensors[19][1]) if out.sensors[19][0] else None
                        hotspot_val = float(out.sensors[27][1]) if out.sensors[27][0] else None
                        if util_val is not None or hotspot_val is not None:
                            return (
                                round(max(0.0, min(100.0, util_val)), 1) if util_val is not None else None,
                                round(hotspot_val, 1) if hotspot_val is not None else None,
                            )
                return None, None
            finally:
                adl.ADL2_Main_Control_Destroy(ctx)
        except Exception:
            return None, None

    @classmethod
    def _read_windows_gpu(cls) -> dict[str, Any] | None:
        """Query Windows DXGI (total VRAM + vendor) + PDH (system-wide dedicated VRAM used)."""
        if platform.system() != "Windows":
            return None
        try:
            import ctypes
            from ctypes import wintypes

            class GUID(ctypes.Structure):
                _fields_ = [
                    ("Data1", wintypes.DWORD),
                    ("Data2", wintypes.WORD),
                    ("Data3", wintypes.WORD),
                    ("Data4", ctypes.c_ubyte * 8),
                ]

            def _guid(s: str) -> GUID:
                import uuid
                return GUID.from_buffer_copy(uuid.UUID(s).bytes_le)

            class LUID(ctypes.Structure):
                _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", ctypes.c_long)]

            class DXGI_ADAPTER_DESC1(ctypes.Structure):
                _fields_ = [
                    ("Description", ctypes.c_wchar * 128),
                    ("VendorId", ctypes.c_uint32),
                    ("DeviceId", ctypes.c_uint32),
                    ("SubSysId", ctypes.c_uint32),
                    ("Revision", ctypes.c_uint32),
                    ("DedicatedVideoMemory", ctypes.c_size_t),
                    ("DedicatedSystemMemory", ctypes.c_size_t),
                    ("SharedSystemMemory", ctypes.c_size_t),
                    ("AdapterLuid", LUID),
                    ("Flags", ctypes.c_uint32),
                ]

            class DXGI_QUERY_VIDEO_MEMORY_INFO(ctypes.Structure):
                _fields_ = [
                    ("Budget", ctypes.c_uint64),
                    ("CurrentUsage", ctypes.c_uint64),
                    ("AvailableForReservation", ctypes.c_uint64),
                    ("CurrentReservation", ctypes.c_uint64),
                ]

            dxgi = ctypes.WinDLL("dxgi.dll")
            iid_factory1 = _guid("770aae78-f26f-4dba-a829-253c83d1b387")
            iid_adapter3 = _guid("645967A4-1392-4310-A798-8053CE3E93FD")

            create_factory1 = dxgi.CreateDXGIFactory1
            create_factory1.argtypes = [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
            create_factory1.restype = ctypes.HRESULT

            factory = ctypes.c_void_p()
            if create_factory1(ctypes.byref(iid_factory1), ctypes.byref(factory)) != 0 or not factory:
                return None

            def _vtable_fn(obj_ptr: ctypes.c_void_p, index: int, restype, *argtypes):
                vtbl = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
                return ctypes.cast(vtbl[index], ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes))

            release_fn = lambda p: _vtable_fn(p, 2, ctypes.c_ulong)(p) if p else 0
            enum_adapters1 = _vtable_fn(factory, 12, ctypes.c_int32, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))

            vendor_map = {0x1002: "amd", 0x10DE: "nvidia", 0x8086: "intel"}
            best: tuple[int, dict[str, Any]] | None = None

            try:
                idx = 0
                while True:
                    adapter1 = ctypes.c_void_p()
                    hr = enum_adapters1(factory, idx, ctypes.byref(adapter1))
                    idx += 1
                    if hr != 0 or not adapter1:
                        break
                    try:
                        get_desc1 = _vtable_fn(adapter1, 10, ctypes.c_int32, ctypes.POINTER(DXGI_ADAPTER_DESC1))
                        desc = DXGI_ADAPTER_DESC1()
                        if get_desc1(adapter1, ctypes.byref(desc)) != 0:
                            continue
                        if desc.Flags & 2:  # DXGI_ADAPTER_FLAG_SOFTWARE
                            continue
                        total_bytes = int(desc.DedicatedVideoMemory)
                        if total_bytes <= 0:
                            continue

                        used_bytes: int | None = cls._read_windows_system_vram_used_bytes()
                        if used_bytes is None:
                            qi = _vtable_fn(adapter1, 0, ctypes.c_int32, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p))
                            adapter3 = ctypes.c_void_p()
                            if qi(adapter1, ctypes.byref(iid_adapter3), ctypes.byref(adapter3)) == 0 and adapter3:
                                try:
                                    qvmi = _vtable_fn(
                                        adapter3, 14, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(DXGI_QUERY_VIDEO_MEMORY_INFO)
                                    )
                                    mem_info = DXGI_QUERY_VIDEO_MEMORY_INFO()
                                    if qvmi(adapter3, 0, 0, ctypes.byref(mem_info)) == 0:
                                        used_bytes = int(mem_info.CurrentUsage)
                                finally:
                                    release_fn(adapter3)

                        total_gb = round(total_bytes / _BYTES_PER_GIB, 2)
                        used_gb = round(used_bytes / _BYTES_PER_GIB, 2) if used_bytes is not None else None
                        pct = round(100.0 * used_bytes / total_bytes, 1) if used_bytes is not None else None
                        vendor = vendor_map.get(int(desc.VendorId), "dxgi")
                        cand = {
                            "gpu_vendor": vendor,
                            "gpu_util_percent": None,
                            "gpu_vram_used_gb": used_gb,
                            "gpu_vram_total_gb": total_gb,
                            "gpu_vram_percent": pct,
                            "gpu_hotspot_temp_c": None,
                        }
                        if best is None or total_bytes > best[0]:
                            best = (total_bytes, cand)
                    finally:
                        release_fn(adapter1)
            finally:
                release_fn(factory)

            if best is None:
                return None
            result = best[1]
            if result.get("gpu_vendor") == "amd":
                util_pct, hotspot_c = cls._read_windows_amd_adl()
                result["gpu_util_percent"] = util_pct
                result["gpu_hotspot_temp_c"] = hotspot_c
            return result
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
        if platform.system() == "Windows":
            win_gpu = self._read_windows_gpu()
            if win_gpu is not None:
                return win_gpu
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
