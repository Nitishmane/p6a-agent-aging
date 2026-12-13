"""Process, host and co-tenant measurements taken every SAMPLE_PERIOD_S."""
import ctypes
import re
import subprocess

import psutil

# phys_footprint from proc_pid_rusage(RUSAGE_INFO_V2). Unlike RSS it counts compressed and
# swapped dirty pages, so a leak stays visible when macOS is under memory pressure.
_libproc = ctypes.CDLL("/usr/lib/libproc.dylib")


class _RusageV2(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(f, ctypes.c_uint64) for f in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins",
        "ri_wired_size", "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
        "ri_proc_exit_abstime", "ri_child_user_time", "ri_child_system_time", "ri_child_pkg_idle_wkups",
        "ri_child_interrupt_wkups", "ri_child_pageins", "ri_child_elapsed_abstime", "ri_diskio_bytesread",
        "ri_diskio_byteswritten")]


def phys_footprint(pid: int) -> int | None:
    buf = _RusageV2()
    if _libproc.proc_pid_rusage(int(pid), 2, ctypes.byref(buf)) != 0:
        return None
    return buf.ri_phys_footprint

POWER_RE = re.compile(r'"SystemPowerIn"=(\d+)')
THERM_RE = re.compile(r"(CPU_Scheduler_Limit|CPU_Available_CPUs|CPU_Speed_Limit)\s*=\s*(\d+)")


def proc_tree_stats(procs: list[psutil.Process], prefix: str) -> dict:
    rss = vms = fds = threads = foot = 0
    alive = 0
    for p in procs:
        try:
            with p.oneshot():
                mi = p.memory_info()
                rss += mi.rss
                vms += mi.vms
                threads += p.num_threads()
                fds += p.num_fds()
                foot += phys_footprint(p.pid) or 0
            alive += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return {f"{prefix}_nproc": alive, f"{prefix}_rss": rss, f"{prefix}_footprint": foot, f"{prefix}_vms": vms,
            f"{prefix}_fds": fds, f"{prefix}_threads": threads}


def host_stats() -> dict:
    sw = psutil.swap_memory()
    vm = psutil.virtual_memory()
    out = {"host_swap_used": sw.used, "host_mem_avail": vm.available, "host_mem_used": vm.used,
           "host_cpu_pct": psutil.cpu_percent(interval=None)}
    try:
        txt = subprocess.run(["ioreg", "-rn", "AppleSmartBattery"], capture_output=True, text=True,
                             timeout=5).stdout
        m = POWER_RE.search(txt)
        out["host_power_mw"] = int(m.group(1)) if m else None
    except (OSError, subprocess.TimeoutExpired):
        out["host_power_mw"] = None
    try:
        txt = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=5).stdout
        for k, v in THERM_RE.findall(txt):
            out[f"therm_{k}"] = int(v)
        out["therm_warning"] = "No thermal warning level has been recorded" not in txt
        out["therm_perf_warning"] = "No performance warning level has been recorded" not in txt
    except (OSError, subprocess.TimeoutExpired):
        pass
    return out


def co_tenants(own_pids: set[int], top: int = 5) -> list[dict]:
    """Highest-CPU processes that are not ours, so a soak can say what else ran."""
    rows = []
    for p in psutil.process_iter(["pid", "name", "cpu_percent", "memory_info"]):
        if p.info["pid"] in own_pids:
            continue
        mi = p.info["memory_info"]
        rows.append({"pid": p.info["pid"], "name": p.info["name"], "cpu": p.info["cpu_percent"] or 0.0,
                     "rss": mi.rss if mi else 0})
    rows.sort(key=lambda r: r["cpu"], reverse=True)
    return rows[:top]
