# ARIA 7.0 PRO MAX — Streamlit Pro Studio

Production-grade AI Assistant, Multi-Brain Cloudflare Router, and Video Studio supporting both **Streamlit Cloud** (lightweight, resource-capped) and **Windows Desktop** (full FFmpeg, Playwright, local files, and desktop automation).

## Key Upgrades in 7.0 PRO MAX
- **Streamlit Performance**: Lazy-loaded heavy modules, `@st.cache_resource` / `@st.cache_data`, rerun prompt deduplication, memory-safe uploads.
- **Multi-Brain Routing**: Passes `task_type` (`general_fast`, `coding`, `roman_urdu`, `urdu_script`, `complex_reasoning`, `video_script`, `research`) to Cloudflare Workers AI.
- **Video Studio Presets**: `Economy` (480p), `Balanced` (720p), `High Quality` (1080p) with global render concurrency guard and environment-capped FFmpeg threads.
- **Priority Task Manager**: `MultitaskScheduler` with priority queue, `dedup_key` duplicate prevention, exponential backoff retries, timeouts, and live Task Monitor UI.
- **Real Diagnostics**: Verifies live Cloudflare connectivity, API key auth, model availability, RAM, CPU, FFmpeg, storage, Video Studio, and Task Manager.

## Streamlit Cloud Deployment
1. Push this directory to GitHub.
2. Create an app on **share.streamlit.io** pointing to `app.py`.
3. Add Secrets (`CLOUDFLARE_API_URL`, `ARIA_API_KEY`, optional `GEMINI_API_KEY`, `ARIA_ENV = "cloud"`).
4. `packages.txt` installs `ffmpeg` and `chromium` automatically.

## Windows Desktop Deployment
1. `python -m venv .venv && .venv\Scripts\activate`
2. `pip install -r requirements.txt`
3. `playwright install chromium` (optional for HTML5 Studio)
4. Set `ARIA_ENV=desktop`, `CLOUDFLARE_API_URL`, and `ARIA_API_KEY`, then run `streamlit run app.py`.
