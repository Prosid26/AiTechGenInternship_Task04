"""Local launcher for ATG_ObjectTracking opening the dark AI Vision Web Workspace."""

from __future__ import annotations

import os
import threading
import time
import webbrowser

import uvicorn

from backend_config import apply_thread_caps, get_config


def _open_browser(url: str) -> None:
    time.sleep(1.2)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    cfg = get_config()
    apply_thread_caps(cfg.omp_num_threads)
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8500"))
    url = f"http://{host}:{port}"

    print(f"\n  ATG_ObjectTracking starting at {url}")
    print(f"  Health endpoint: {url}/health")
    print("  Press Ctrl+C to stop.\n")

    if os.getenv("OPEN_BROWSER", "1") == "1":
        threading.Thread(target=_open_browser, args=(url,), daemon=True).start()

    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        reload=False,
        log_level=cfg.log_level.lower(),
    )


if __name__ == "__main__":
    main()
