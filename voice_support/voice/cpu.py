"""Whether an x86-64 CPU has what x86-64-v2 asks for.

numpy 2.4 and later are built for x86-64-v2 and fail to import without it,
so requirements.txt keeps numpy below 2.4. That cannot last, so a CPU
without it is warned about now, before an update stops working on it.
"""

from __future__ import annotations

import platform
from pathlib import Path

# What numpy checks for its X86_V2 baseline, by /proc/cpuinfo's names.
X86_64_V2_FLAGS = (
    "sse",
    "sse2",
    "pni",
    "ssse3",
    "sse4_1",
    "sse4_2",
    "popcnt",
    "cx16",
    "lahf_lm",
)


def missing_x86_64_v2(
    cpuinfo: str | None = None, machine: str | None = None
) -> list[str]:
    """The x86-64-v2 flags this CPU lacks; none on other architectures, or
    when /proc/cpuinfo cannot say."""
    if (machine or platform.machine()) not in ("x86_64", "AMD64"):
        return []
    if cpuinfo is None:
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        except OSError:
            return []
    for line in cpuinfo.splitlines():
        name, _, value = line.partition(":")
        if name.strip() == "flags":
            flags = set(value.split())
            return [flag for flag in X86_64_V2_FLAGS if flag not in flags]
    return []
