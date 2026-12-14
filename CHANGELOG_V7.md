# ARIA 7.0 PRO MAX — Detailed Changelog

## 1. Cloudflare Workers AI API (`aria-cloudflare-ai-api`)
- **Verified Model Registry**: Updated `wrangler.toml` and `src/index.js` to verified Cloudflare Workers AI IDs (`@cf/meta/llama-3.1-8b-instruct-fast`, `@cf/qwen/qwen3-30b-a3b-fp8`, `@cf/meta/llama-3.3-70b-instruct-fp8-fast`, `@cf/qwen/qwen2.5-coder-32b-instruct`, `@cf/qwen/qwq-32b`, `@cf/meta/llama-4-scout-17b-16e-instruct`) while preserving backward-compatible aliases (`qwen-2.5-72b`, `deepseek-r1-32b`, `gemma-3-12b`).
- **8-Intent Multi-Brain Routing**: Classifies `ordinary_fast`, `coding`, `reasoning`, `research`, `video_scripting`, `roman_urdu`, `urdu_script`, and `general`, saving daily neurons by routing short greetings/simple queries to `llama-3.1-8b-instruct-fast`.
- **Resilience & Quota Handling**: Added per-model timeouts, exponential backoff on transient failures, and instant structured HTTP `429` (`neuron_quota_exceeded`) on Cloudflare `4006` errors without wasted retries.
- **Security & Observability**: Added constant-time `ARIA_API_KEY` verification, configurable `ALLOWED_ORIGINS` CORS, per-IP `RATE_LIMIT_PER_MIN`, 140KB payload guard (including chunked requests), `X-Request-Id` tracing, and SSE streaming headers (`X-Model-Used`, `X-Intent-Routed`).

## 2. Streamlit Cloud & Desktop Studio (`aria_streamlit_pro`)
- **Streamlit Performance Optimization (`app.py`)**:
  - Lazy-loaded heavy modules (`VideoStudioEngine`, `auto_edit_video_file`, `DevAssistant`, `WebResearchAgent`, `get_local_brain`, `fetch_weather`, `run_health_checks`) to eliminate cold-start and rerun CPU spikes.
  - Added `@st.cache_data(ttl=20)` for Cloudflare `/health` status pill.
  - Removed eager MP4 `vf.read()` calls from chat history and video gallery loops to prevent memory spikes on reruns.
- **Cloud vs. Desktop Separation (`utils/runtime_env.py`)**:
  - Auto-detects `streamlit_cloud` vs `windows_desktop` vs `linux_local`, enforcing safe concurrency (`1` render on Cloud, `2` on Desktop) and disabling desktop automation & auto CPU `llama-server` on Cloud.
- **Persistent Task Queue (`core/cloud_task_queue.py`)**:
  - Added SQLite-backed `CloudTaskQueue` with priority ordering, semaphore concurrency limits, SHA-256 rerun deduplication (`dedup_window_sec=15`), cooperative cancellation, retry policies, timeouts, and task history.
- **Video Studio Quality Presets (`video_studio/studio_engine.py`)**:
  - Added `economy` (480p, 20 FPS), `balanced` (720p, 24 FPS), and `high_quality` (1080p, 30 FPS) presets with backward compatibility for legacy preset keys and module-level render concurrency guard.
- **Real Diagnostics (`utils/diagnostics.py`)**:
  - Replaced simulated/static checks with live Cloudflare `/health` + `/v1/models` auth probes, real RAM/CPU telemetry, FFmpeg/FFprobe/Playwright/Edge-TTS checks, disk space, and Task Queue stats.
- **Provider Client (`ai/multi_provider.py`)**:
  - Added immediate break on `4006` / `neuron_quota_exceeded` and preserved `model="auto"` across transient retries.
