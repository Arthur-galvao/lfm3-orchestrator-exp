"""Hardware safety guardrails (RAM, Windows PDH VRAM, AMD ADL2 GPU thermals) for local training."""

from __future__ import annotations

import ctypes
import gc
import subprocess
import sys
import time
from typing import Any

import psutil

# ADL2 constants (AMD Display Library SDK)
_ADL_MAX_PATH = 256
_ADL_PMLOG_MAX_SENSORS = 256
_ADL_PMLOG_TEMPERATURE_EDGE = 8
_ADL_PMLOG_FAN_RPM = 14
_ADL_PMLOG_TEMPERATURE_HOTSPOT = 27
_PDH_FMT_DOUBLE = 0x00000200

_MALLOC_CALLBACK_REF: Any = None


def _get_c_malloc_callback() -> Any:
    """Return a cached C-ABI malloc callback for ADL2_Main_Control_Create."""
    global _MALLOC_CALLBACK_REF
    if _MALLOC_CALLBACK_REF is not None:
        return _MALLOC_CALLBACK_REF

    libc = None
    for lib_name in ("ucrtbase.dll", "msvcrt.dll"):
        try:
            libc = ctypes.CDLL(lib_name)
            break
        except OSError:
            continue
    if libc is None:
        libc = ctypes.cdll.msvcrt

    libc.malloc.argtypes = [ctypes.c_size_t]
    libc.malloc.restype = ctypes.c_void_p

    cb_type = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)

    def _adl_malloc(size: int) -> int | None:
        return libc.malloc(max(1, int(size)))

    _MALLOC_CALLBACK_REF = cb_type(_adl_malloc)
    return _MALLOC_CALLBACK_REF


def read_ram_stats() -> dict[str, float]:
    """Read system RAM totals and availability in GB via psutil."""
    vm = psutil.virtual_memory()
    gb = 1024.0 ** 3
    return {
        "ram_total_gb": round(float(vm.total) / gb, 2),
        "ram_used_gb": round(float(vm.used) / gb, 2),
        "ram_free_gb": round(float(vm.available) / gb, 2),
        "ram_pct": round(float(vm.percent), 1),
    }


def _expand_pdh_paths(pdh: Any, pattern: str) -> list[str]:
    from ctypes import wintypes

    sz = wintypes.DWORD(0)
    pdh.PdhExpandWildCardPathW(None, pattern, None, ctypes.byref(sz), 0)
    if sz.value == 0:
        return []
    buf = ctypes.create_unicode_buffer(sz.value)
    rc = pdh.PdhExpandWildCardPathW(None, pattern, buf, ctypes.byref(sz), 0)
    if rc != 0:
        return []
    raw = ctypes.wstring_at(buf, sz.value)
    return [p for p in raw.split("\x00") if p]


def _read_vram_pdh() -> dict[str, float | None]:
    from ctypes import wintypes

    class _PDH_FMT_VALUE(ctypes.Union):
        _fields_ = [
            ("longValue", ctypes.c_long),
            ("doubleValue", ctypes.c_double),
            ("largeValue", ctypes.c_longlong),
        ]

    class _PDH_FMT_COUNTERVALUE(ctypes.Structure):
        _fields_ = [("CStatus", wintypes.DWORD), ("u", _PDH_FMT_VALUE)]

    pdh = ctypes.WinDLL("pdh.dll")
    h_query = wintypes.HANDLE()
    if pdh.PdhOpenQueryW(None, None, ctypes.byref(h_query)) != 0:
        return {"vram_dedicated_mb": None, "vram_shared_mb": None}

    try:
        ded_paths = _expand_pdh_paths(pdh, r"\GPU Adapter Memory(*)\Dedicated Usage")
        shr_paths = _expand_pdh_paths(pdh, r"\GPU Adapter Memory(*)\Shared Usage")
        if not ded_paths and not shr_paths:
            return {"vram_dedicated_mb": None, "vram_shared_mb": None}

        ded_handles: list[Any] = []
        shr_handles: list[Any] = []
        for path in ded_paths:
            h = wintypes.HANDLE()
            if pdh.PdhAddEnglishCounterW(h_query, path, None, ctypes.byref(h)) == 0:
                ded_handles.append(h)
        for path in shr_paths:
            h = wintypes.HANDLE()
            if pdh.PdhAddEnglishCounterW(h_query, path, None, ctypes.byref(h)) == 0:
                shr_handles.append(h)

        if not ded_handles and not shr_handles:
            return {"vram_dedicated_mb": None, "vram_shared_mb": None}

        if pdh.PdhCollectQueryData(h_query) != 0:
            return {"vram_dedicated_mb": None, "vram_shared_mb": None}

        def _sum_mb(handles: list[Any]) -> float | None:
            if not handles:
                return None
            total_bytes = 0.0
            any_ok = False
            for h in handles:
                val = _PDH_FMT_COUNTERVALUE()
                if pdh.PdhGetFormattedCounterValue(h, _PDH_FMT_DOUBLE, None, ctypes.byref(val)) == 0:
                    total_bytes += float(val.u.doubleValue)
                    any_ok = True
            return round(total_bytes / (1024.0 * 1024.0), 1) if any_ok else None

        return {
            "vram_dedicated_mb": _sum_mb(ded_handles),
            "vram_shared_mb": _sum_mb(shr_handles),
        }
    finally:
        try:
            pdh.PdhCloseQuery(h_query)
        except Exception:
            pass


def read_vram_stats() -> dict[str, float | None]:
    """Read Windows GPU Adapter Memory Dedicated/Shared usage (MB) fast and safely."""
    if sys.platform != "win32":
        return {"vram_dedicated_mb": None, "vram_shared_mb": None}

    try:
        res = _read_vram_pdh()
        if res["vram_dedicated_mb"] is not None or res["vram_shared_mb"] is not None:
            return res
    except Exception:
        pass

    # Fast PowerShell fallback with strict timeout if PDH is unavailable
    try:
        ps_cmd = (
            "$c = Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage',"
            "'\\GPU Adapter Memory(*)\\Shared Usage' -ErrorAction Stop; "
            "$d = ($c.CounterSamples | Where-Object {$_.Path -like '*dedicated usage*'} | Measure-Object CookedValue -Sum).Sum; "
            "$s = ($c.CounterSamples | Where-Object {$_.Path -like '*shared usage*'} | Measure-Object CookedValue -Sum).Sum; "
            "Write-Output \"$d,$s\""
        )
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=1.4,
        )
        if out.returncode == 0 and "," in out.stdout:
            d_str, s_str = out.stdout.strip().splitlines()[-1].split(",", 1)
            return {
                "vram_dedicated_mb": round(float(d_str) / (1024.0 * 1024.0), 1),
                "vram_shared_mb": round(float(s_str) / (1024.0 * 1024.0), 1),
            }
    except Exception:
        pass

    return {"vram_dedicated_mb": None, "vram_shared_mb": None}


def read_amd_gpu_temp() -> dict[str, float | int | None]:
    """Read AMD GPU edge/hotspot temperature (C) and fan RPM via atiadlxx.dll (ADL2)."""
    fallback: dict[str, float | int | None] = {
        "gpu_edge_c": None,
        "gpu_hotspot_c": None,
        "gpu_fan_rpm": None,
    }
    if sys.platform != "win32":
        return fallback

    try:
        adl = ctypes.CDLL("atiadlxx.dll")
    except OSError:
        return fallback

    class _AdapterInfo(ctypes.Structure):
        _fields_ = [
            ("iSize", ctypes.c_int),
            ("iAdapterIndex", ctypes.c_int),
            ("strUDID", ctypes.c_char * _ADL_MAX_PATH),
            ("iBusNumber", ctypes.c_int),
            ("iDeviceNumber", ctypes.c_int),
            ("iFunctionNumber", ctypes.c_int),
            ("iVendorID", ctypes.c_int),
            ("strAdapterName", ctypes.c_char * _ADL_MAX_PATH),
            ("strDisplayName", ctypes.c_char * _ADL_MAX_PATH),
            ("iPresent", ctypes.c_int),
            ("iExist", ctypes.c_int),
            ("strDriverPath", ctypes.c_char * _ADL_MAX_PATH),
            ("strDriverPathExt", ctypes.c_char * _ADL_MAX_PATH),
            ("strPNPString", ctypes.c_char * _ADL_MAX_PATH),
            ("iOSDisplayIndex", ctypes.c_int),
        ]

    class _ADLSingleSensorData(ctypes.Structure):
        _fields_ = [("supported", ctypes.c_int), ("value", ctypes.c_int)]

    class _ADLPMLogDataOutput(ctypes.Structure):
        _fields_ = [("size", ctypes.c_int), ("sensors", _ADLSingleSensorData * _ADL_PMLOG_MAX_SENSORS)]

    ctx = ctypes.c_void_p()
    try:
        cb = _get_c_malloc_callback()
        if adl.ADL2_Main_Control_Create(cb, 1, ctypes.byref(ctx)) != 0 or not ctx.value:
            return fallback

        n_adapters = ctypes.c_int(0)
        if adl.ADL2_Adapter_NumberOfAdapters_Get(ctx, ctypes.byref(n_adapters)) != 0 or n_adapters.value <= 0:
            return fallback

        info_arr = (_AdapterInfo * n_adapters.value)()
        if adl.ADL2_Adapter_AdapterInfo_Get(ctx, info_arr, ctypes.sizeof(info_arr)) != 0:
            return fallback

        seen_bus: set[int] = set()
        candidates: list[int] = []
        for i in range(n_adapters.value):
            a = info_arr[i]
            if a.iBusNumber in seen_bus:
                continue
            seen_bus.add(a.iBusNumber)
            if a.iPresent or a.iExist:
                candidates.append(int(a.iAdapterIndex))
        if not candidates:
            candidates = [int(info_arr[0].iAdapterIndex)]

        for adapter_idx in candidates:
            edge_c: float | None = None
            hotspot_c: float | None = None
            fan_rpm: int | None = None

            if hasattr(adl, "ADL2_New_QueryPMLogData_Get"):
                pm_out = _ADLPMLogDataOutput()
                pm_out.size = ctypes.sizeof(pm_out)
                if adl.ADL2_New_QueryPMLogData_Get(ctx, adapter_idx, ctypes.byref(pm_out)) == 0:
                    s_edge = pm_out.sensors[_ADL_PMLOG_TEMPERATURE_EDGE]
                    if s_edge.supported:
                        edge_c = float(s_edge.value)
                    s_hot = pm_out.sensors[_ADL_PMLOG_TEMPERATURE_HOTSPOT]
                    if s_hot.supported:
                        hotspot_c = float(s_hot.value)
                    s_fan = pm_out.sensors[_ADL_PMLOG_FAN_RPM]
                    if s_fan.supported:
                        fan_rpm = int(s_fan.value)

            if edge_c is None and hasattr(adl, "ADL2_OverdriveN_Temperature_Get"):
                temp = ctypes.c_int(0)
                if adl.ADL2_OverdriveN_Temperature_Get(ctx, adapter_idx, 1, ctypes.byref(temp)) == 0:
                    val = float(temp.value)
                    if val > 200.0:
                        val /= 1000.0
                    edge_c = round(val, 1)

            if edge_c is not None or hotspot_c is not None:
                return {
                    "gpu_edge_c": edge_c,
                    "gpu_hotspot_c": hotspot_c,
                    "gpu_fan_rpm": fan_rpm,
                }
        return fallback
    except Exception:
        return fallback
    finally:
        if ctx.value:
            try:
                adl.ADL2_Main_Control_Destroy(ctx)
            except Exception:
                pass


def count_llama_servers() -> int:
    """Count running llama-server processes."""
    count = 0
    for proc in psutil.process_iter(["name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if name in ("llama-server.exe", "llama-server"):
                count += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return count


def read_hw_snapshot() -> dict[str, Any]:
    """Read combined RAM, VRAM, AMD GPU temperature, and llama-server count."""
    snap: dict[str, Any] = {}
    snap.update(read_ram_stats())
    snap.update(read_vram_stats())
    snap.update(read_amd_gpu_temp())
    snap["llama_server_count"] = count_llama_servers()
    return snap


def summarize_hw_snapshots(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize peak resource usage (and min free RAM) across generation snapshots."""
    if not snapshots:
        snap = read_hw_snapshot()
        return {
            "ram_used_gb": snap["ram_used_gb"],
            "ram_free_gb": snap["ram_free_gb"],
            "vram_dedicated_mb": snap.get("vram_dedicated_mb"),
            "gpu_edge_c": snap.get("gpu_edge_c"),
            "gpu_hotspot_c": snap.get("gpu_hotspot_c"),
        }

    def _max_opt(key: str) -> float | None:
        vals = [float(s[key]) for s in snapshots if s.get(key) is not None]
        return max(vals) if vals else None

    return {
        "ram_used_gb": max(float(s["ram_used_gb"]) for s in snapshots),
        "ram_free_gb": min(float(s["ram_free_gb"]) for s in snapshots),
        "vram_dedicated_mb": _max_opt("vram_dedicated_mb"),
        "gpu_edge_c": _max_opt("gpu_edge_c"),
        "gpu_hotspot_c": _max_opt("gpu_hotspot_c"),
    }


def format_hw_line(phase: str, snap: dict[str, Any]) -> str:
    """Format a concise 1-line hardware telemetry string."""
    ded = snap.get("vram_dedicated_mb")
    shr = snap.get("vram_shared_mb")
    vram_str = f"{ded:.0f}/{shr:.0f}MB" if ded is not None and shr is not None else (
        f"{ded:.0f}MB" if ded is not None else "N/A"
    )
    edge = snap.get("gpu_edge_c")
    hot = snap.get("gpu_hotspot_c")
    fan = snap.get("gpu_fan_rpm")
    if edge is not None or hot is not None:
        e_str = f"{edge:.0f}" if edge is not None else "?"
        h_str = f"{hot:.0f}" if hot is not None else "?"
        f_str = f" fan={fan}rpm" if fan is not None else ""
        gpu_str = f"{e_str}/{h_str}C{f_str}"
    else:
        gpu_str = "N/A"

    return (
        f"[HW {phase}] RAM={snap['ram_used_gb']:.2f}/{snap['ram_total_gb']:.2f}GB "
        f"({snap['ram_pct']:.1f}%, free={snap['ram_free_gb']:.2f}GB) "
        f"VRAM={vram_str} GPU={gpu_str} llama={snap.get('llama_server_count', 0)}"
    )


def enforce_hw_safety(
    phase: str,
    *,
    max_ram_pct: float = 88.0,
    min_free_ram_gb: float = 1.8,
    max_vram_mb: float = 7500.0,
    cooldown_edge_c: float = 82.0,
    abort_edge_c: float = 90.0,
    cooldown_hotspot_c: float = 95.0,
    abort_hotspot_c: float = 104.0,
    cooldown_sec: float = 25.0,
    max_cooldowns: int = 4,
) -> dict[str, Any]:
    """Log hardware snapshot and enforce thermal, RAM, and VRAM safety thresholds."""

    def _is_temp_abort(s: dict[str, Any]) -> bool:
        edge = s.get("gpu_edge_c")
        hot = s.get("gpu_hotspot_c")
        return (edge is not None and edge >= abort_edge_c) or (hot is not None and hot >= abort_hotspot_c)

    def _is_temp_warm(s: dict[str, Any]) -> bool:
        edge = s.get("gpu_edge_c")
        hot = s.get("gpu_hotspot_c")
        return (edge is not None and edge >= cooldown_edge_c) or (hot is not None and hot >= cooldown_hotspot_c)

    def _is_mem_critical(s: dict[str, Any]) -> bool:
        ded = s.get("vram_dedicated_mb")
        return (
            float(s["ram_pct"]) > max_ram_pct
            or float(s["ram_free_gb"]) < min_free_ram_gb
            or (ded is not None and float(ded) > max_vram_mb)
        )

    snap = read_hw_snapshot()
    print(format_hw_line(phase, snap), flush=True)

    if _is_temp_abort(snap):
        raise RuntimeError(
            f"[HW {phase}] GPU thermal abort: edge={snap.get('gpu_edge_c')}C (limit {abort_edge_c}C), "
            f"hotspot={snap.get('gpu_hotspot_c')}C (limit {abort_hotspot_c}C)"
        )

    cooldowns = 0
    while _is_temp_warm(snap) and cooldowns < max_cooldowns:
        cooldowns += 1
        print(
            f"[HW {phase}] GPU warm (edge={snap.get('gpu_edge_c')}C, hotspot={snap.get('gpu_hotspot_c')}C); "
            f"sleeping {cooldown_sec:.1f}s ({cooldowns}/{max_cooldowns})...",
            flush=True,
        )
        time.sleep(cooldown_sec)
        snap = read_hw_snapshot()
        print(format_hw_line(f"{phase}:cool{cooldowns}", snap), flush=True)
        if _is_temp_abort(snap):
            raise RuntimeError(
                f"[HW {phase}] GPU thermal abort after cooldown {cooldowns}: "
                f"edge={snap.get('gpu_edge_c')}C (limit {abort_edge_c}C), "
                f"hotspot={snap.get('gpu_hotspot_c')}C (limit {abort_hotspot_c}C)"
            )

    if _is_mem_critical(snap):
        print(
            f"[HW {phase}] Memory pressure (RAM={snap['ram_pct']:.1f}%, free={snap['ram_free_gb']:.2f}GB, "
            f"VRAM={snap.get('vram_dedicated_mb')}MB); running gc.collect() + 2s...",
            flush=True,
        )
        gc.collect()
        time.sleep(2.0)
        snap = read_hw_snapshot()
        print(format_hw_line(f"{phase}:post_gc", snap), flush=True)
        if float(snap["ram_pct"]) > max_ram_pct or float(snap["ram_free_gb"]) < min_free_ram_gb:
            raise RuntimeError(
                f"[HW {phase}] RAM safety abort: {snap['ram_pct']:.1f}% > {max_ram_pct:.1f}% or "
                f"free {snap['ram_free_gb']:.2f}GB < {min_free_ram_gb:.2f}GB"
            )
        ded = snap.get("vram_dedicated_mb")
        if ded is not None and float(ded) > max_vram_mb:
            raise RuntimeError(
                f"[HW {phase}] VRAM safety abort: {ded:.1f}MB > {max_vram_mb:.1f}MB"
            )

    return snap
