# app.py — Quiver AI (Ollama + Streamlit) with dynamic presets (fixed rerun)
import base64, requests, streamlit as st

OLLAMA = "http://localhost:11434"

# -------------------- Brand / Logo --------------------
BRAND_NAME = "Quiver AI"
BRAND_ACCENT = "#5B8CFF"
BRAND_ACCENT_2 = "#8C5BFF"

def make_logo_svg(text_left="Quiver", text_right="AI"):
    return f"""
<svg width="260" height="64" viewBox="0 0 520 128" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="grad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{BRAND_ACCENT}"/>
      <stop offset="100%" stop-color="{BRAND_ACCENT_2}"/>
    </linearGradient>
    <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="2" stdDeviation="2" flood-opacity="0.25"/>
    </filter>
  </defs>
  <circle cx="48" cy="48" r="34" stroke="url(#grad)" stroke-width="10" fill="none" filter="url(#shadow)"/>
  <path d="M64 64 L88 88" stroke="url(#grad)" stroke-width="10" stroke-linecap="round"/>
  <path d="M88 40 L120 40" stroke="url(#grad)" stroke-width="10" stroke-linecap="round"/>
  <path d="M120 40 l-14 -10 M120 40 l-14 10" stroke="url(#grad)" stroke-width="10" stroke-linecap="round"/>
  <g font-family="ui-sans-serif, -apple-system, Segoe UI, Roboto, Helvetica, Arial" font-weight="700">
    <text x="150" y="54" font-size="36" fill="#111">{text_left}</text>
    <text x="150" y="90" font-size="32" fill="url(#grad)">{text_right}</text>
  </g>
</svg>
""".strip()

def svg_to_data_uri(svg: str) -> str:
    b64 = base64.b64encode(svg.encode("utf-8")).decode()
    return f"data:image/svg+xml;base64,{b64}"

LOGO_SVG = make_logo_svg()
LOGO_DATA_URI = svg_to_data_uri(LOGO_SVG)

# -------------------- Streamlit UI --------------------
st.set_page_config(page_title=BRAND_NAME, page_icon="🏹", layout="centered")

st.markdown(
    f"""
    <div style="display:flex;align-items:center;gap:14px;margin-bottom:8px;">
      <img src="{LOGO_DATA_URI}" alt="{BRAND_NAME} logo" height="48">
      <div>
        <div style="font-size:28px;font-weight:800;line-height:1">{BRAND_NAME}</div>
        <div style="font-size:13px;color:#666;line-height:1.2">Local model switcher • private by default</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("---")
st.caption("Choose a model, chat, and (optionally) attach an image for vision models like LLaVA or Qwen-VL.")

# ---------- Helpers ----------
def safe_rerun():
    """Works across Streamlit versions."""
    try:
        st.rerun()
    except AttributeError:
        # older Streamlit
        st.experimental_rerun()

@st.cache_data(ttl=10)
def list_models():
    try:
        r = requests.get(f"{OLLAMA}/api/tags", timeout=5)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception as e:
        st.error(f"Could not reach Ollama at {OLLAMA}. Is it running? ({e})")
        return []

def pick_first_available(candidates, available):
    for c in candidates:
        for a in available:
            if a == c or a.startswith(c):
                return a
    return available[0] if available else ""

def ollama_chat(model, messages, image_bytes=None, system_prompt="", options=None):
    """
    Send chat to Ollama. If image_bytes is provided, attach it using the Ollama
    'images' field on the *last* user message.
    """
    # Build base payload
    payload = {"model": model, "messages": [], "stream": False}

    # Optional system prompt
    if system_prompt:
        payload["messages"].append({"role": "system", "content": system_prompt})

    # Copy earlier turns (user/assistant) as plain strings
    # messages is your st.session_state.history, e.g. [{"role":"user","content":"hi"}, ...]
    if messages[:-1]:
        payload["messages"].extend(messages[:-1])

    # Last message is the current user input; attach image via "images" if present
    last_user_text = messages[-1]["content"]
    user_msg = {"role": "user", "content": last_user_text}
    if image_bytes is not None:
        b64 = base64.b64encode(image_bytes).decode()
        user_msg["images"] = [b64]   # <-- Ollama format
    payload["messages"].append(user_msg)

    # Generation options (temperature, num_ctx, etc.)
    if options:
        payload["options"] = options

    # Call Ollama
    r = requests.post(f"{OLLAMA}/api/chat", json=payload, timeout=120)
    # If Ollama returns a 4xx/5xx, show the body to help debug (e.g., non-vision model with images)
    if r.status_code != 200:
        try:
            err = r.json()
        except Exception:
            err = r.text
        raise Exception(f"{r.status_code} Error from Ollama: {err}")

    data = r.json()
    return data["message"]["content"]


# ---------- Presets (shown ABOVE Settings) ----------
with st.sidebar:
    st.image(LOGO_DATA_URI, caption=BRAND_NAME, use_container_width=True)

    available = list_models()

    if "model_name" not in st.session_state:
        default_general = pick_first_available(
            ["llama3.2:3b-instruct", "llama3.2", "llama3.1:8b", "llama3.1:7b", "llama3.1:8b-instruct"], available
        )
        st.session_state.model_name = default_general
    if "temperature" not in st.session_state:
        st.session_state.temperature = 0.6
    if "num_ctx" not in st.session_state:
        st.session_state.num_ctx = 4096
    if "sys_prompt" not in st.session_state:
        st.session_state.sys_prompt = ""

    st.subheader("Presets")

    preset_defs = {
        "General": {
            "candidates": ["llama3.2:3b-instruct", "llama3.2", "llama3.1:8b", "llama3.1:7b", "llama3.1:8b-instruct"],
            "temperature": 0.6, "num_ctx": 4096, "sys_prompt": "",
            "note": "Balanced chat."
        },
        "Coding": {
            "candidates": ["qwen2.5-coder:7b", "qwen2.5-coder:3b", "qwen2.5-coder", "deepseek-coder", "codestral", "codellama"],
            "temperature": 0.3, "num_ctx": 4096,
            "sys_prompt": "You are a meticulous coding assistant. Prefer concise, runnable examples with brief reasoning. Avoid hallucinating APIs.",
            "note": "Lower temperature for deterministic code."
        },
        "Tutor": {
            "candidates": ["phi3.5:mini", "phi3:mini-128k", "phi3:mini", "gemma:2b-instruct", "mistral:7b-instruct"],
            "temperature": 0.5, "num_ctx": 8192,
            "sys_prompt": (
                "You are a friendly tutor for a 9-year-old. Use short sentences, simple words, and engaging questions. "
                "Give step-by-step explanations, 2–3 sentences at a time. Avoid unsafe or adult topics."
            ),
            "note": "Kid-friendly tone and pacing."
        },
        "Vision": {
            "candidates": ["llava:v1.6", "llava:7b", "qwen2.5-vl:7b", "qwen2-vl", "moondream"],
            "temperature": 0.2, "num_ctx": 4096,
            "sys_prompt": "You describe images carefully, reading any visible text and noting uncertainty.",
            "note": "For image understanding (upload an image)."
        },
    }

    chosen_preset = st.radio(
        "Pick a preset",
        list(preset_defs.keys()),
        help="Presets auto-select the best available model you have installed."
    )
    if st.button("Apply preset"):
        p = preset_defs[chosen_preset]
        resolved = pick_first_available(p["candidates"], available)
        st.session_state.model_name = resolved
        st.session_state.temperature = p["temperature"]
        st.session_state.num_ctx = p["num_ctx"]
        st.session_state.sys_prompt = p["sys_prompt"]
        st.success(f"{chosen_preset} preset applied → {resolved}")
        safe_rerun()  # <-- was st.experimental_rerun()

    with st.expander("Preset resolutions (what I found installed)", expanded=False):
        for name, p in preset_defs.items():
            resolved = pick_first_available(p["candidates"], available) if available else "(no models found)"
            st.markdown(f"- **{name}** → `{resolved}`  — {p['note']}")

    st.markdown("---")

    # ---------- Settings (below presets) ----------
    st.header("Settings")
    if not available:
        st.warning("No models detected. Use `ollama pull ...` in Terminal to add some.")
    st.selectbox(
        "Model",
        options=available,
        index=(available.index(st.session_state.model_name) if st.session_state.model_name in available and available else 0),
        key="model_name",
        help="Picked automatically by presets; you can override here."
    )
    st.text_area("System prompt (optional)", key="sys_prompt")
    st.slider("Temperature", 0.0, 1.5, key="temperature")
    st.select_slider(
        "Context window (tokens)",
        options=[2048, 4096, 8192, 16384, 32768, 65536, 131072],
        key="num_ctx",
        help="On 8 GB RAM, prefer 2–8k for responsiveness."
    )

# ---------- Chat state ----------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------- Transcript ----------
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ---------- New message & optional image ----------
img_file = st.file_uploader("Optional image (PNG/JPG) for vision models", type=["png","jpg","jpeg"])
user_msg = st.chat_input("Type your message")

if user_msg:
    st.session_state.history.append({"role":"user", "content":user_msg})
    image_bytes = img_file.read() if img_file else None
    try:
        reply = ollama_chat(
            model=st.session_state.model_name,
            messages=st.session_state.history,
            image_bytes=image_bytes,
            system_prompt=st.session_state.sys_prompt,
            options={"temperature": float(st.session_state.temperature), "num_ctx": int(st.session_state.num_ctx)}
        )
    except Exception as e:
        reply = f"Error contacting Ollama: {e}"

    st.session_state.history.append({"role":"assistant", "content":reply})
    safe_rerun()  # <-- was st.experimental_rerun()
