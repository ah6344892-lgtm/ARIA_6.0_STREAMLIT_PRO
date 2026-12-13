"""
app.py
ARIA 6.0 PRO — Branded Streamlit Cloud AI & Video Studio.
Features:
- Hybrid AI Brain: Cloudflare Workers AI (Qwen2.5-72B + Coder-32B) + Built-in 1GB Self-Downloading Brain + Gemini
- Roman Urdu + Coding Chat with live Video Studio, Research, Weather & Dev tool execution
- Pro Video Studio (AI Codex Motion Graphics, Hybrid Pro, Procedural HD, Edge-TTS, ASS Captions, Auto-Editor)
- Dev Coder, Deep Web Research, and System Diagnostics
"""

import os
import tempfile
from pathlib import Path

import streamlit as st

from ai.gemini_client import GeminiClient
from ai.local_brain import LOCAL_BRAIN_CATALOG, get_local_brain
from core.agent_core import AriaBrain
from core.memory_manager import MemoryManager
from dev_assistant.dev_assistant import DevAssistant
from research.weather_tool import get_weather as fetch_weather
from research.web_research_agent import WebResearchAgent
from storage.conversation_store import ConversationStore
from storage.database import Database
from storage.settings_manager import SettingsManager
from utils.diagnostics import run_health_checks
from video_studio.auto_editor import auto_edit_video_file
from video_studio.studio_engine import VideoStudioEngine

st.set_page_config(
    page_title="ARIA 6.0 PRO — AI Video & Codex Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Branded Cyber-Navy UI Styling
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #0d1f3c 0%, #080d18 55%, #050811 100%);
    }
    .aria-hero {
        background: linear-gradient(135deg, rgba(0,180,255,0.14), rgba(124,58,237,0.14));
        border: 1px solid rgba(0,180,255,0.35);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 16px;
    }
    .aria-hero h1 {
        margin: 0;
        font-size: 1.75rem;
        color: #f8fafc;
        letter-spacing: 0.5px;
    }
    .aria-hero p {
        margin: 4px 0 0 0;
        color: #94a3b8;
        font-size: 0.92rem;
    }
    .aria-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        background: rgba(16,185,129,0.16);
        color: #34d399;
        border: 1px solid rgba(16,185,129,0.4);
        margin-top: 8px;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #00b4ff, #2563eb);
        border: none;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


@st.cache_resource
def init_studio_services():
    os.makedirs("data/videos", exist_ok=True)
    db = Database(db_path="data/aria_streamlit.db")
    settings = SettingsManager(
        db=db,
        legacy_config_path="",
        legacy_v5_db="",
        legacy_v4_db="",
        legacy_v3_db="",
        legacy_v2_db="",
    )
    # Hydrate from Streamlit Secrets / Env if present
    cf_url = _get_secret("CLOUDFLARE_API_URL") or settings.get(
        "secondary_llm_url", "https://aria-cloudflare-ai-api.ah6344892.workers.dev/v1"
    )
    cf_key = _get_secret("ARIA_API_KEY") or settings.get("secondary_llm_key", "")
    gem_key = _get_secret("GEMINI_API_KEY") or settings.get("gemini_api_key", "")
    updates = {"secondary_llm_url": cf_url}
    if cf_key:
        updates["secondary_llm_key"] = cf_key
    if gem_key:
        updates["gemini_api_key"] = gem_key
    settings.update_many(updates)

    convs = ConversationStore(db=db)
    memory = MemoryManager(db=db)
    client = GeminiClient(settings_manager=settings)
    brain = AriaBrain(settings_manager=settings, memory_manager=memory, conversation_store=convs, gemini_client=client)
    research = WebResearchAgent(db=db, gemini_client=client)
    dev_assist = DevAssistant(gemini_client=client)
    video_studio = VideoStudioEngine(db=db, settings_manager=settings, gemini_client=client, research_agent=research)
    return {
        "db": db,
        "settings": settings,
        "convs": convs,
        "memory": memory,
        "client": client,
        "brain": brain,
        "research": research,
        "dev": dev_assist,
        "video": video_studio,
    }


svc = init_studio_services()
settings: SettingsManager = svc["settings"]
client: GeminiClient = svc["client"]
brain: AriaBrain = svc["brain"]
video_studio: VideoStudioEngine = svc["video"]
research_agent: WebResearchAgent = svc["research"]
dev_assist: DevAssistant = svc["dev"]

# ------------------------------------------------------------------
# SIDEBAR — AI BRAIN & CLOUDFLARE SETTINGS
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧠 AI Brain Control")
    mode_options = ["auto", "cloudflare", "builtin_1gb", "gemini"]
    cur_mode = settings.get("ai_brain_mode", "auto")
    if cur_mode not in mode_options:
        cur_mode = "auto"

    brain_mode = st.selectbox(
        "Brain Mode",
        options=mode_options,
        index=mode_options.index(cur_mode),
        format_func=lambda x: {
            "auto": "Auto (Cloudflare 72B -> Built-in 1GB)",
            "cloudflare": "Cloudflare AI (72B + Coder-32B)",
            "builtin_1gb": "Built-in 1GB Brain (Server GGUF)",
            "gemini": "Google Gemini API",
        }[x],
    )

    with st.expander("☁️ Cloudflare AI Settings", expanded=True):
        cf_url = st.text_input(
            "Worker URL (/v1)",
            value=settings.get("secondary_llm_url", "https://aria-cloudflare-ai-api.ah6344892.workers.dev/v1"),
        )
        cf_model = st.text_input("Model", value=settings.get("secondary_llm_model", "auto") or "auto")
        cf_key = st.text_input(
            "ARIA_API_KEY",
            value=settings.get("secondary_llm_key", ""),
            type="password",
            help="Cloudflare Worker par set ki gayi secret key",
        )

    with st.expander("📦 Built-in 1GB Brain (Auto-Download)"):
        lb_options = list(LOCAL_BRAIN_CATALOG.keys())
        cur_lb = settings.get("local_brain_model", "qwen2.5-1.5b")
        if cur_lb not in lb_options:
            cur_lb = lb_options[0]
        lb_model = st.selectbox("1GB Brain Model", options=lb_options, index=lb_options.index(cur_lb))
        lb_stat = get_local_brain().get_status_summary(lb_model)
        st.caption(f"Status: **{lb_stat['status']}** — {lb_stat['detail']}")
        if st.button("⬇️ Download / Prepare 1GB Brain", use_container_width=True):
            with st.spinner("Downloading runtime + 1GB GGUF brain..."):
                try:
                    lb = get_local_brain()
                    lb.ensure_runtime()
                    path = lb.download_brain(lb_model)
                    st.success(f"Ready: {path.name}")
                except Exception as exc:
                    st.error(f"Download error: {exc}")

    with st.expander("✨ Optional Gemini API"):
        gem_key = st.text_input("Gemini API Key", value=settings.get("gemini_api_key", ""), type="password")
        gem_model = st.text_input("Gemini Model", value=settings.get("gemini_model", "gemini-2.5-flash"))

    if st.button("💾 Save Brain Settings", type="primary", use_container_width=True):
        settings.update_many(
            {
                "ai_brain_mode": brain_mode,
                "local_brain_model": lb_model,
                "secondary_llm_url": cf_url.strip(),
                "secondary_llm_model": cf_model.strip() or "auto",
                "secondary_llm_key": cf_key.strip(),
                "gemini_api_key": gem_key.strip(),
                "gemini_model": gem_model.strip() or "gemini-2.5-flash",
            }
        )
        st.success("Settings saved!")
        st.rerun()

# ------------------------------------------------------------------
# BRANDED HERO HEADER
# ------------------------------------------------------------------
active_label = client.get_active_backend_label()
st.markdown(
    f"""
    <div class="aria-hero">
        <h1>🎬 ARIA 6.0 PRO — AI VIDEO & CODEX STUDIO</h1>
        <p>Roman Urdu + Pro Coding Brain • Automated HD Motion-Graphics Video Generator • Cloud Powered</p>
        <span class="aria-badge">ACTIVE BRAIN: {active_label}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_chat, tab_video, tab_dev, tab_diag = st.tabs(
    ["💬 AI Chat (Roman Urdu & Code)", "🎬 Pro Video Studio", "💻 Dev Coder & Research", "⚙️ System & Diagnostics"]
)

# ------------------------------------------------------------------
# TAB 1: AI CHAT WITH TOOL EXECUTION
# ------------------------------------------------------------------
with tab_chat:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {"role": "assistant", "content": "Assalam-o-Alaikum Boss! Main ARIA 6.0 Pro hoon — Roman Urdu chat, coding, ya AI video banane ke liye hukam dein."}
        ]

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("video_path") and os.path.exists(msg["video_path"]):
                st.video(msg["video_path"])
                with open(msg["video_path"], "rb") as vf:
                    st.download_button(
                        "⬇️ Download MP4",
                        data=vf.read(),
                        file_name=os.path.basename(msg["video_path"]),
                        mime="video/mp4",
                        key=f"dl_{msg['video_path']}_{id(msg)}",
                    )

    user_msg = st.chat_input("Boss, kuch poochein ya likhein: 'ak video bnani thi AI facts par'...")
    if user_msg:
        st.session_state.chat_history.append({"role": "user", "content": user_msg})
        svc["convs"].add_turn("user", user_msg, source="streamlit")
        with st.chat_message("user"):
            st.markdown(user_msg)

        with st.chat_message("assistant"):
            with st.spinner(f"ARIA soch rahi hai ({active_label})..."):
                try:
                    res = brain.think(user_message=user_msg)
                    reply = res.get("reply", "Ji Boss!")
                    steps = res.get("steps") or []
                    model_used = res.get("model_used", active_label)
                except Exception as exc:
                    reply = f"Boss, AI error aaya: {exc}"
                    steps = []
                    model_used = "error"

            st.markdown(reply)
            st.caption(f"Engine: `{model_used}`")
            extra_video = ""

            for step in steps:
                stype = str(step.get("type", "")).lower()
                if stype in ("ai_code_video", "create_video"):
                    vprompt = step.get("prompt") or user_msg
                    vfmt = step.get("format") or "auto"
                    vqual = step.get("quality") or "720p_fast"
                    with st.status(f"🎬 Video Studio chal raha hai: {vprompt[:60]}...", expanded=True) as status:
                        vres = video_studio.create_or_run_project(
                            prompt=vprompt,
                            on_progress=lambda m: st.write(f"• {m}"),
                            burn_captions=bool(step.get("burn_captions", True)),
                            include_music=True,
                            fetch_web_media=False,
                            quality_preset=vqual,
                            format_override=vfmt,
                            render_mode="ai_codex",
                        )
                        if vres.get("ok") and vres.get("mp4_path"):
                            status.update(label="✅ Video Ready!", state="complete")
                            extra_video = vres["mp4_path"]
                            st.video(extra_video)
                            with open(extra_video, "rb") as vf:
                                st.download_button(
                                    "⬇️ Download Rendered MP4",
                                    data=vf.read(),
                                    file_name=os.path.basename(extra_video),
                                    mime="video/mp4",
                                )
                        else:
                            status.update(label="❌ Video Render Failed", state="error")
                            st.error(vres.get("message", "Unknown video error"))
                elif stype == "get_weather":
                    city = step.get("city") or "Taunsa, Pakistan"
                    w = fetch_weather(city)
                    st.info(f"🌤️ {w.get('summary', w)}")
                elif stype in ("deep_research", "web_research", "web_search"):
                    q = step.get("query") or user_msg
                    with st.spinner(f"🔍 Researching: {q}"):
                        rr = research_agent.research(q, max_results=4)
                        st.markdown(rr.get("summary", ""))

            svc["convs"].add_turn("model", reply, source="aria")
            st.session_state.chat_history.append(
                {"role": "assistant", "content": reply, "video_path": extra_video}
            )

# ------------------------------------------------------------------
# TAB 2: PRO VIDEO STUDIO
# ------------------------------------------------------------------
with tab_video:
    sub_create, sub_edit, sub_gallery = st.tabs(["🎥 Create AI Video", "✂️ Auto-Editor", "📁 Recent Videos"])

    with sub_create:
        col1, col2 = st.columns([2, 1])
        with col1:
            v_prompt = st.text_area(
                "Video Topic / Script Prompt",
                value="5 mind-blowing AI facts in 2026 that will change your life",
                height=100,
            )
            v_title = st.text_input("Custom Video Title (Optional)", placeholder="e.g. AI Revolution 2026")
            v_ref_url = st.text_input("Reference Inspiration URL (Optional)", placeholder="https://...")
        with col2:
            v_format = st.selectbox(
                "Aspect Ratio / Format",
                options=["short_9_16", "long_16_9", "auto"],
                format_func=lambda x: {
                    "short_9_16": "Reel / Shorts (9:16 Vertical)",
                    "long_16_9": "YouTube Landscape (16:9)",
                    "auto": "Auto Detect from Prompt",
                }[x],
            )
            v_mode = st.selectbox(
                "Render Engine",
                options=["ai_codex", "hybrid_pro", "procedural_hd"],
                format_func=lambda x: {
                    "ai_codex": "AI Codex (Live AI Motion Graphics)",
                    "hybrid_pro": "Hybrid Pro (Media + Motion Overlays)",
                    "procedural_hd": "Procedural HD (Fast Geometric)",
                }[x],
            )
            v_quality = st.selectbox("Quality", ["720p_fast", "480p_turbo", "1080p_hd"])
            v_voice = st.selectbox("Narrator Voice", ["male", "female", "ur-PK-AsadNeural", "ur-PK-UzmaNeural"])

        opt1, opt2, opt3 = st.columns(3)
        burn_caps = opt1.checkbox("Burn Subtitles (.ASS)", value=True)
        inc_music = opt2.checkbox("Ambient Music + Ducking", value=True)
        web_media = opt3.checkbox("Fetch Web Media (Hybrid)", value=False)

        if st.button("🚀 Generate Branded HD Video", type="primary", use_container_width=True):
            prog_bar = st.progress(0)
            log_box = st.empty()
            logs = []

            def _on_vid_prog(msg: str):
                logs.append(f"• {msg}")
                log_box.markdown("\n".join(logs[-8:]))
                low = msg.lower()
                if "research" in low:
                    prog_bar.progress(15)
                elif "script" in low or "codex" in low:
                    prog_bar.progress(35)
                elif "voice" in low or "audio" in low:
                    prog_bar.progress(55)
                elif "render" in low or "ffmpeg" in low:
                    prog_bar.progress(80)
                elif "verify" in low:
                    prog_bar.progress(95)

            res = video_studio.create_or_run_project(
                prompt=v_prompt,
                on_progress=_on_vid_prog,
                burn_captions=burn_caps,
                include_music=inc_music,
                fetch_web_media=web_media,
                voice_override=v_voice,
                quality_preset=v_quality,
                custom_title=v_title,
                format_override=v_format,
                render_mode=v_mode,
                reference_url=v_ref_url,
            )
            prog_bar.progress(100 if res.get("ok") else 0)

            if res.get("ok") and res.get("mp4_path"):
                st.success(f"Video Ready! ({res.get('status')})")
                vc1, vc2 = st.columns([2, 1])
                with vc1:
                    st.video(res["mp4_path"])
                    with open(res["mp4_path"], "rb") as vf:
                        st.download_button(
                            "⬇️ Download Final MP4",
                            data=vf.read(),
                            file_name=os.path.basename(res["mp4_path"]),
                            mime="video/mp4",
                            use_container_width=True,
                        )
                with vc2:
                    if res.get("thumbnail_path") and os.path.exists(res["thumbnail_path"]):
                        st.image(res["thumbnail_path"], caption="Auto-Generated Thumbnail", use_container_width=True)
                    if res.get("publish_pack_path") and os.path.exists(res["publish_pack_path"]):
                        with open(res["publish_pack_path"], "r", encoding="utf-8", errors="replace") as pf:
                            st.text_area("YouTube SEO Publish Pack", value=pf.read(), height=220)
                if res.get("ai_code"):
                    with st.expander("🐍 View Generated AI Motion-Graphics Code"):
                        st.code(res["ai_code"], language="python")
            else:
                st.error(res.get("message", "Video generation failed."))

    with sub_edit:
        st.markdown("#### ✂️ Upload Raw Video for Auto-Editing (Jump Cuts + Color Grade + Audio Master)")
        up_vid = st.file_uploader("Upload MP4 / MOV", type=["mp4", "mov", "mkv"])
        ae_title = st.text_input("Overlay Title (Optional)")
        ae_aspect = st.selectbox("Target Aspect", ["auto", "9:16", "16:9"])
        ae_silence = st.checkbox("Remove Dead Silence (Jump Cuts)", value=True)
        if up_vid and st.button("✨ Run Auto-Editor", type="primary"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(up_vid.read())
                tmp_path = tmp.name
            with st.spinner("Auto-editing video with FFmpeg..."):
                out = auto_edit_video_file(
                    input_path=tmp_path,
                    target_aspect=ae_aspect,
                    title=ae_title,
                    remove_silence=ae_silence,
                    gemini_client=client,
                )
            if out.get("ok") and out.get("mp4_path") and os.path.exists(out["mp4_path"]):
                st.success(out.get("message", "Auto-Edit Complete!"))
                st.video(out["mp4_path"])
                with open(out["mp4_path"], "rb") as f:
                    st.download_button("⬇️ Download Edited MP4", f.read(), file_name=os.path.basename(out["mp4_path"]), mime="video/mp4")
            else:
                st.error(out.get("message", "Auto-edit failed."))

    with sub_gallery:
        projects = video_studio.list_projects(limit=12)
        if not projects:
            st.info("Abhi koi video render nahi hui. 'Create AI Video' tab se pehli video banayein!")
        for proj in projects:
            mp4 = proj.get("output_mp4_path") or ""
            with st.expander(f"🎬 {proj.get('title', 'Untitled')} ({proj.get('status')}) — {proj.get('created_at')}"):
                st.write(f"**Prompt:** {proj.get('prompt', '')}")
                if mp4 and os.path.exists(mp4):
                    st.video(mp4)
                    with open(mp4, "rb") as vf:
                        st.download_button("⬇️ Download MP4", vf.read(), file_name=os.path.basename(mp4), mime="video/mp4", key=f"gal_{proj.get('project_id')}")

# ------------------------------------------------------------------
# TAB 3: DEV CODER & DEEP RESEARCH
# ------------------------------------------------------------------
with tab_dev:
    dc1, dc2 = st.columns(2)
    with dc1:
        st.markdown("#### 💻 Pro Code Generator")
        code_lang = st.selectbox("Language", ["Python", "PHP / Laravel", "JavaScript", "HTML / CSS", "Bash"])
        code_prompt = st.text_area("Describe what you want to build", height=120, placeholder="e.g. FastAPI script to resize images in bulk...")
        if st.button("⚡ Generate Production Code", type="primary"):
            with st.spinner("Generating code..."):
                cres = dev_assist.generate_code(prompt=code_prompt, language=code_lang, gemini_client=client)
            if cres.get("ok"):
                st.success(f"Generated using `{cres.get('model')}`")
                st.code(cres["code"], language=code_lang.lower().split()[0])
                st.download_button("⬇️ Download Code", data=cres["code"], file_name="generated_code.txt")
            else:
                st.error(cres.get("error", "Code generation failed."))

    with dc2:
        st.markdown("#### 🔍 Deep Web Research & Live Weather")
        rq = st.text_input("Research Topic", placeholder="e.g. Top AI video trends 2026")
        if st.button("🌐 Run Deep Research"):
            with st.spinner("Researching web sources..."):
                rres = research_agent.research(rq, max_results=5)
            st.markdown(rres.get("summary", "No summary."))
            if rres.get("summary"):
                st.download_button("⬇️ Download Research (.md)", data=rres["summary"], file_name="research_report.md")

        st.divider()
        w_city = st.text_input("Weather City", value="Taunsa, Pakistan")
        if st.button("🌤️ Check Live Weather"):
            w = fetch_weather(w_city)
            st.info(w.get("summary", str(w)))

# ------------------------------------------------------------------
# TAB 4: DIAGNOSTICS
# ------------------------------------------------------------------
with tab_diag:
    st.markdown("#### ⚙️ Cloud Studio Health & Diagnostics")
    if st.button("🩺 Run Full Health Check", type="primary"):
        rep = run_health_checks(settings.get_all(), db=svc["db"], gemini_client=client)
        for k, v in rep.items():
            icon = "✅" if v.get("ok") else "⚠️"
            st.write(f"{icon} **{k}** (`{v.get('status')}`): {v.get('detail')}")
