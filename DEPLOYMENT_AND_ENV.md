# ARIA 7.0 PRO MAX — Deployment, Environment Variables & Architecture Guide

## 1. Environment Variables & Secrets

### A. Streamlit Cloud (`.streamlit/secrets.toml` or Streamlit Cloud Secrets UI)
| Key | Required | Description |
| :--- | :--- | :--- |
| `CLOUDFLARE_API_URL` | Recommended | Your Cloudflare Worker URL ending in `/v1` (e.g., `https://aria-cloudflare-ai-api.<user>.workers.dev/v1`) |
| `ARIA_API_KEY` | Recommended | Bearer secret matching `ARIA_API_KEY` on Cloudflare Worker |
| `GEMINI_API_KEY` | Optional | Optional Google Gemini fallback key |
| `ARIA_API_TIMEOUT` | Optional | Request timeout in seconds (default `180`) |
| `ARIA_FORCE_CLOUD` | Optional | Set `"1"` to force lightweight Cloud limits during testing |

### B. Cloudflare Workers AI (`wrangler.toml` + Secrets)
| Variable / Secret | Default | Description |
| :--- | :--- | :--- |
| `ARIA_API_KEY` (Secret) | *(optional)* | Required Bearer / `x-api-key` for `/v1/*` and `/api/chat` |
| `DEFAULT_MODEL` | `auto` | Intent-based multi-brain router |
| `FAST_MODEL` | `@cf/meta/llama-3.1-8b-instruct-fast` | Fast neuron-saving path for short ordinary chat |
| `ROMAN_URDU_MODEL` | `@cf/qwen/qwen3-30b-a3b-fp8` | Roman Urdu, Urdu script, and video scripting |
| `STRONG_CHAT_MODEL` | `@cf/meta/llama-3.3-70b-instruct-fp8-fast` | Research & complex general chat |
| `CODING_MODEL` | `@cf/qwen/qwen2.5-coder-32b-instruct` | Code generation, audit & debugging |
| `REASONING_MODEL` | `@cf/qwen/qwq-32b` | Deep reasoning fallback |
| `FALLBACK_MODEL` | `@cf/meta/llama-4-scout-17b-16e-instruct` | Fast multimodal/multilingual failover |
| `ALLOWED_ORIGINS` | `*` | Comma-separated allowed CORS origins |
| `RATE_LIMIT_PER_MIN` | `60` | Per-IP rate limit (10–300) |

---

## 2. Cloudflare Workers AI Deployment
1. Push `aria-cloudflare-ai-api` to GitHub.
2. In **Cloudflare Dashboard -> Workers & Pages -> Create -> Import a repository**, connect the repo (`wrangler.toml` is auto-detected) and click **Deploy**.
3. Go to **Settings -> Variables and Secrets** and add `ARIA_API_KEY` as a **Secret**.
4. Verify live health: `GET https://<your-worker>.workers.dev/health`.

## 3. Streamlit Cloud Deployment
1. Push `aria_streamlit_pro` to GitHub (`main` branch, main file `app.py`).
2. `packages.txt` installs `ffmpeg` and `chromium`; `requirements.txt` installs `streamlit`, `requests`, `pillow`, `numpy`, `edge-tts`, `imageio-ffmpeg`, `playwright`.
3. In **Streamlit Cloud -> App Settings -> Secrets**, add:
   ```toml
   CLOUDFLARE_API_URL = "https://<your-worker>.workers.dev/v1"
   ARIA_API_KEY = "<your-secret-key>"
   ```
4. Streamlit Cloud automatically runs in **Lightweight Web Mode** (`max_concurrent_renders = 1`, `balanced` 720p default, no CPU `llama-server` auto-spawning, no Windows desktop automation).

## 4. Windows Desktop Compatibility
1. Install Python 3.11+ and FFmpeg (`imageio-ffmpeg` is included, or system `ffmpeg` in `PATH`).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   playwright install chromium
   ```
3. Run locally:
   ```bash
   streamlit run app.py
   ```
4. On Windows Desktop (`utils/runtime_env.py` detects `windows_desktop`), ARIA unlocks:
   - `max_concurrent_renders = 2` and `High Quality (1080p, 30 FPS)` default
   - Full local FFmpeg + Chromium rendering
   - Windows application adapters & optional local 1GB GGUF brain

## 5. Known Limitations
- **Cloudflare Free Tier (10,000 Neurons/Day)**: When Cloudflare's daily free allocation is exhausted (`4006`), the Worker returns HTTP `429` (`neuron_quota_exceeded`) immediately. Configure an optional `GEMINI_API_KEY`, Groq key, or Cloudflare Workers Paid plan to continue seamlessly.
- **Playwright Chromium on Streamlit Cloud**: If headless Chromium is unavailable or memory-constrained on a shared container, `VideoStudioEngine` falls back cleanly to `hybrid_pro` / `procedural_hd` FFmpeg rendering.
- **In-Memory Worker Rate Limiter**: Cloudflare Worker per-IP rate limiting uses isolate-local memory (`RATE_BUCKETS`), which resets when a Worker isolate recycles.
