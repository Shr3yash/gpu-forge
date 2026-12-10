# GPU Forge
Local, single-user full-stack learning app. Python 3 standard library backend, SQLite persistence, vanilla HTML/CSS/JS frontend. No npm or API keys.

Run `python3 server.py` from this directory and visit http://127.0.0.1:8000. Or open index.html directly for offline mode (browser local storage only). Server binds to localhost; not designed for public deployment or multiple users. Browser progress is primary; server backup is restored when browser has no saved progress.

31 missions, checkpoints, XP, rank, lab notes, daily recall and four simulators. Lab completion is self-reported, not automatically verified. The simulations are conceptual, not hardware measurements. Actual CUDA/NCCL labs need NVIDIA GPU access; profiler counters may require permissions.

References: https://docs.nvidia.com/cuda/ ; https://triton-lang.org/main/getting-started/tutorials/ ; https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/ ; https://docs.nvidia.com/nsight-systems/ ; https://docs.nvidia.com/nsight-compute/ ; https://github.com/gpu-mode/lectures

## Local server and GitHub Pages

`python3 server.py` serves this directory at http://127.0.0.1:8000 and stores a localhost-only SQLite backup in `progress.db`.

https://shr3yash.github.io/gpu-forge/ is the static GitHub Pages site. Progress stays in the browser under the `forge-v1` localStorage key. The page calls `/api/progress` only when it is opened from that local server, so the public site keeps working with no backend. Opening `index.html` directly uses localStorage the same way.
