"""Measure a single-process offline demo run with the real corpus index."""

import ctypes
import json
import platform
import sys

from fastapi.testclient import TestClient

from app.api.rag import get_rag
from app.llm.gateway import Result
from app.main import app
from app.rag.hybrid import HybridRAG


def peak_bytes() -> int:
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                ("peak_paged_pool", ctypes.c_size_t), ("paged_pool", ctypes.c_size_t),
                ("peak_nonpaged_pool", ctypes.c_size_t), ("nonpaged_pool", ctypes.c_size_t),
                ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD
        ]
        if not psapi.GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
        return counters.peak_working_set
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


class OfflineProbe:
    def __init__(self, vector: list[float]):
        self.vector = vector

    def embed(self, text: str) -> Result:
        return Result(model="offline-probe", provider="fake", vector=self.vector)

    def generate(self, role: str, text: str, version: str, **kwargs) -> Result:
        passage = json.loads(text.splitlines()[-1])["passages"][0]
        return Result(model="offline-probe", provider="fake", text=f"Example [{passage['id']}].")


def main() -> None:
    rag = HybridRAG.from_disk()
    rag.gateway = OfflineProbe(rag.vectors[0].tolist())
    app.dependency_overrides[get_rag] = lambda: rag
    try:
        with TestClient(app) as client:
            response = client.post("/v1/demo/run", json={"question": rag.chunks[0].title})
            response.raise_for_status()
    finally:
        app.dependency_overrides.clear()
    peak = peak_bytes()
    print(json.dumps({
        "platform": platform.system(), "python": platform.python_version(),
        "chunks": len(rag.chunks), "dimensions": int(rag.vectors.shape[1]),
        "graph_edges": rag.graph.number_of_edges(), "demo_requests": 1,
        "provider": "offline fake", "peak_mib": round(peak / 1024**2, 2),
        "budget_mib": 512, "within_budget": peak < 512 * 1024**2,
    }, indent=2))
    if peak >= 512 * 1024**2:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
