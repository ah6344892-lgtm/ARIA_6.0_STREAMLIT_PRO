# ARIA 6.0 PRO — Streamlit Cloud AI & Video Studio

Branded web edition of **ARIA 6.0 Pro** with:
- **Cloudflare Workers AI (72B Roman Urdu + 32B Coder)** — 0% server RAM, ultra-fast
- **Built-in 1GB Self-Downloading Brain** (`Qwen2.5-1.5B-Instruct` GGUF) — auto-downloads on demand if no API key is set
- **AI Pro Video Studio** (`ai_codex`, `hybrid_pro`, `procedural_hd`, Edge-TTS, `.ass` captions, FFmpeg MP4 render, Auto-Editor)
- **Dev Coder & Deep Web Research**

## GitHub -> Streamlit Cloud Deploy (3 Steps)
1. Push this folder to a **GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io) -> **New app** -> Select your repo and **`app.py`**.
3. Open **Advanced settings -> Secrets** and add your Cloudflare Worker key:
   ```toml
   ARIA_API_KEY = "YOUR_CLOUDFLARE_ARIA_API_KEY"
   CLOUDFLARE_API_URL = "https://aria-cloudflare-ai-api.ah6344892.workers.dev/v1"
   ```
4. Click **Deploy!** (`packages.txt` installs `ffmpeg` automatically.)
