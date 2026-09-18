"""
Streamlit dashboard for the Image Steganography project
(Srivastava, Dixit, Srivastava — ISCON 2023).

Run with:
    pip install streamlit pillow numpy sympy
    streamlit run app.py

Three tabs:
  1. Hide a Message   -- embed text into an uploaded image, download the result
  2. Extract a Message -- recover text from a stego image
  3. Compare All Techniques -- run LSB, R-Channel+RSA, and RSA+LSB side by side
     on the same image and see MSE/PSNR for each
"""
import io
import os
import uuid

import numpy as np
import streamlit as st
from PIL import Image

from lsb_stego import embed_lsb, extract_lsb
from r_channel_stego import generate_small_keypair, embed_r_channel, extract_r_channel
from rsa_lsb_stego import rsa_lsb_embed, rsa_lsb_extract
from rsa_utils import generate_keypair
from metrics import calculate_mse, calculate_psnr, calculate_capacity
from pixel_analysis import plot_lsb_effect, plot_channel_effect

st.set_page_config(page_title="Image Steganography Dashboard", page_icon="🖼️", layout="wide")

# Each browser session gets its own temp subfolder. Without this, every
# user's uploads/results would land in the same fixed filenames
# (streamlit_tmp/cover.png etc.) and overwrite each other if the app is
# ever shared with more than one person at a time.
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:12]
TMP_DIR = os.path.join("streamlit_tmp", st.session_state.session_id)
os.makedirs(TMP_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# Visual identity -- shared with the project's PDF roadmap & results
# dashboard: violet/pink/amber gradient brand, RGB-channel accent
# colors mapped to the three techniques (red = R-Channel, green = LSB,
# blue = RSA+LSB) so results read consistently across every deliverable.
# ---------------------------------------------------------------------
TECH_COLORS = {
    "LSB": "#10b981",
    "R-Channel + RSA": "#ef4444",
    "RSA + LSB": "#3b82f6",
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@600;700;800&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;600&display=swap');

html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Poppins', sans-serif !important; }
code, .stCode, [data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace !important; }

.stApp { background: #f5f6fb; }

/* Gradient hero banner */
.hero-banner {
    background: linear-gradient(120deg, #7c3aed 0%, #d6409f 55%, #f59e0b 100%);
    border-radius: 18px;
    padding: 30px 34px;
    margin-bottom: 22px;
    color: white;
    box-shadow: 0 8px 24px rgba(124, 58, 237, 0.25);
}
.hero-banner h1 {
    margin: 0 0 6px 0;
    font-size: 30px;
    font-weight: 800;
    color: white !important;
}
.hero-banner p {
    margin: 0;
    opacity: 0.92;
    font-size: 14.5px;
    max-width: 62ch;
    line-height: 1.5;
}
.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.22);
    padding: 4px 14px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.5px;
    margin-bottom: 12px;
}

/* Tabs -- pill style */
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
    background: white;
    border-radius: 999px !important;
    padding: 8px 20px;
    border: 1px solid #e5e7eb;
    font-weight: 600;
    color: #4b5563;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(120deg, #7c3aed, #d6409f) !important;
    color: white !important;
    border: none !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(120deg, #7c3aed, #d6409f);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 0.55rem 1.4rem;
    box-shadow: 0 4px 12px rgba(124, 58, 237, 0.25);
    transition: transform 0.12s ease;
}
.stButton > button:hover { transform: translateY(-1px); filter: brightness(1.05); }

/* Metric cards */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 14px 18px;
    box-shadow: 0 2px 8px rgba(17, 17, 26, 0.05);
}
[data-testid="stMetricValue"] { color: #7c3aed; font-weight: 700; }

/* File uploader / text inputs */
[data-testid="stFileUploader"], .stTextArea textarea, .stTextInput input {
    border-radius: 12px !important;
}
[data-testid="stFileUploader"] {
    background: white;
    border: 1.5px dashed #c4b5fd;
    padding: 6px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e5e7eb;
}

/* Section subheaders get a small gradient underline */
h3 { position: relative; padding-bottom: 8px; }
h3::after {
    content: "";
    position: absolute;
    left: 0; bottom: 0;
    width: 46px; height: 3px;
    border-radius: 3px;
    background: linear-gradient(90deg, #7c3aed, #f59e0b);
}
</style>
""", unsafe_allow_html=True)

TECHNIQUES = ["LSB", "R-Channel + small RSA (paper's method)", "RSA (secure) + LSB"]


def pil_to_png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def save_temp(img, name):
    path = os.path.join(TMP_DIR, name)
    img.save(path)
    return path


# ---- session state: keys generated during this browser session ----
st.session_state.setdefault("small_keys", None)
st.session_state.setdefault("rsa_keys", None)

st.markdown("""
<div class="hero-banner">
    <div class="hero-tag">SRIVASTAVA ET AL. · ISCON 2023</div>
    <h1>🖼️ Image Steganography Dashboard</h1>
    <p>Hide and recover secret text inside images using LSB substitution, R-Color
    Channel encoding, and RSA encryption — implemented from
    <em>Data Hiding using Image Steganography</em>.</p>
</div>
""", unsafe_allow_html=True)

tab_hide, tab_extract, tab_compare = st.tabs(
    ["🔐 Hide a Message", "🔓 Extract a Message", "📊 Compare All Techniques"]
)

# =====================================================================
# TAB 1 — HIDE
# =====================================================================
with tab_hide:
    st.subheader("Hide a message inside an image")
    col_in, col_prev = st.columns([1, 1])

    with col_in:
        technique = st.selectbox("Technique", TECHNIQUES, key="hide_technique")
        cover_file = st.file_uploader(
            "Cover image (PNG/BMP/TIFF — lossless formats only)",
            type=["png", "bmp", "tiff"],
            key="hide_upload",
        )
        message = st.text_area(
            "Secret message", "Hello from Tarun's steganography project!", key="hide_msg"
        )
        embed_clicked = st.button("Embed message", type="primary")

    with col_prev:
        if cover_file is not None:
            st.image(cover_file, caption="Cover image preview", use_container_width=True)

    if embed_clicked:
        if cover_file is None:
            st.error("Please upload a cover image first.")
        elif not message:
            st.error("Please enter a message to hide.")
        else:
            cover_img = Image.open(cover_file).convert("RGB")
            cover_path = save_temp(cover_img, "cover.png")
            stego_path = os.path.join(TMP_DIR, "stego.png")
            try:
                if technique == "LSB":
                    embed_lsb(cover_path, message, stego_path)

                elif technique.startswith("R-Channel"):
                    pub, priv = generate_small_keypair()
                    st.session_state.small_keys = (pub, priv)
                    embed_r_channel(cover_path, message, stego_path, pub)
                    st.info(
                        f"Small RSA key generated for this session: public=(e={pub[0]}, "
                        f"n={pub[1]}). Stored automatically — switch to the Extract tab "
                        "and it will be reused."
                    )

                else:  # RSA (secure) + LSB
                    pub, priv = generate_keypair(bits=128)
                    st.session_state.rsa_keys = (pub, priv)
                    rsa_lsb_embed(cover_path, message, stego_path, pub)
                    st.info(
                        "Secure RSA key pair generated for this session and stored "
                        "automatically for the Extract tab."
                    )

                stego_img = Image.open(stego_path).convert("RGB")
                mse = calculate_mse(cover_img, stego_img)
                psnr = calculate_psnr(mse)

                st.success("Message embedded successfully.")
                c1, c2 = st.columns(2)
                c1.image(cover_img, caption="Original", use_container_width=True)
                c2.image(stego_img, caption="Stego image", use_container_width=True)

                m1, m2 = st.columns(2)
                m1.metric("MSE", f"{mse:.6f}")
                m2.metric("PSNR", f"{psnr:.4f} dB")

                st.download_button(
                    "Download stego image",
                    data=pil_to_png_bytes(stego_img),
                    file_name="stego_image.png",
                    mime="image/png",
                )

            except ValueError as e:
                st.error(str(e))

# =====================================================================
# TAB 2 — EXTRACT
# =====================================================================
with tab_extract:
    st.subheader("Extract a hidden message")
    technique2 = st.selectbox("Technique used to hide the message", TECHNIQUES, key="extract_technique")
    stego_file = st.file_uploader(
        "Stego image", type=["png", "bmp", "tiff"], key="extract_upload"
    )

    if technique2.startswith("R-Channel"):
        st.caption(
            "Uses the small RSA key generated in the **Hide** tab during this "
            "session. Re-embed with this technique first if you haven't yet."
        )
    elif technique2.startswith("RSA (secure)"):
        st.caption(
            "Uses the secure RSA key generated in the **Hide** tab during this "
            "session. Re-embed with this technique first if you haven't yet."
        )

    if st.button("Extract message"):
        if stego_file is None:
            st.error("Please upload a stego image.")
        else:
            stego_img = Image.open(stego_file).convert("RGB")
            path = save_temp(stego_img, "to_extract.png")
            try:
                if technique2 == "LSB":
                    recovered = extract_lsb(path)

                elif technique2.startswith("R-Channel"):
                    if st.session_state.small_keys is None:
                        st.error(
                            "No small RSA key found for this session. Embed a "
                            "message with this technique in the Hide tab first."
                        )
                        st.stop()
                    _, priv = st.session_state.small_keys
                    recovered = extract_r_channel(path, priv)

                else:
                    if st.session_state.rsa_keys is None:
                        st.error(
                            "No RSA key found for this session. Embed a message "
                            "with this technique in the Hide tab first."
                        )
                        st.stop()
                    _, priv = st.session_state.rsa_keys
                    recovered = rsa_lsb_extract(path, priv)

                st.success("Message recovered:")
                st.code(recovered)

            except ValueError as e:
                st.error(str(e))

# =====================================================================
# TAB 3 — COMPARE
# =====================================================================
with tab_compare:
    st.subheader("Compare all three techniques on one image")
    compare_file = st.file_uploader(
        "Cover image", type=["png", "bmp", "tiff"], key="compare_upload"
    )
    msg_main = st.text_area(
        "Message for LSB & RSA+LSB",
        "Steganography secures secret data inside images.",
        key="compare_msg",
    )
    msg_small = st.text_input(
        "Shorter ASCII message for R-Channel (small keyspace, keep it brief)",
        "Hi Tarun",
        key="compare_msg_small",
    )

    if st.button("Run comparison", type="primary"):
        if compare_file is None:
            st.error("Please upload a cover image.")
        else:
            cover_img = Image.open(compare_file).convert("RGB")
            cover_path = save_temp(cover_img, "compare_cover.png")
            results = {}

            with st.spinner("Running LSB..."):
                try:
                    p = os.path.join(TMP_DIR, "compare_lsb.png")
                    embed_lsb(cover_path, msg_main, p)
                    out = extract_lsb(p)
                    stego = Image.open(p).convert("RGB")
                    mse = calculate_mse(cover_img, stego)
                    results["LSB"] = (stego, mse, calculate_psnr(mse), out == msg_main)
                except ValueError as e:
                    st.warning(f"LSB technique skipped: {e}")

            with st.spinner("Running R-Channel + small RSA..."):
                try:
                    p = os.path.join(TMP_DIR, "compare_r.png")
                    pub_s, priv_s = generate_small_keypair()
                    embed_r_channel(cover_path, msg_small, p, pub_s)
                    out = extract_r_channel(p, priv_s)
                    stego = Image.open(p).convert("RGB")
                    mse = calculate_mse(cover_img, stego)
                    results["R-Channel + RSA"] = (stego, mse, calculate_psnr(mse), out == msg_small)
                except ValueError as e:
                    st.warning(f"R-Channel technique skipped: {e}")

            with st.spinner("Running RSA (secure) + LSB..."):
                try:
                    p = os.path.join(TMP_DIR, "compare_rl.png")
                    pub, priv = generate_keypair(bits=128)
                    rsa_lsb_embed(cover_path, msg_main, p, pub)
                    out = rsa_lsb_extract(p, priv)
                    stego = Image.open(p).convert("RGB")
                    mse = calculate_mse(cover_img, stego)
                    results["RSA + LSB"] = (stego, mse, calculate_psnr(mse), out == msg_main)
                except ValueError as e:
                    st.warning(f"RSA + LSB technique skipped: {e}")

            if not results:
                st.error("None of the techniques could run -- try a larger cover image or a shorter message.")
                st.stop()

            st.success("Comparison complete.")

            cols = st.columns(len(results) + 1)
            cols[0].image(cover_img, caption="Original", use_container_width=True)
            for i, (name, (stego, mse, psnr, match)) in enumerate(results.items()):
                cols[i + 1].image(stego, caption=name, use_container_width=True)

            st.markdown("#### 📋 Performance comparison")
            rows_html = ""
            for name, (stego, mse, psnr, match) in results.items():
                color = TECH_COLORS.get(name, "#7c3aed")
                badge = "✅ Match" if match else "❌ Mismatch"
                rows_html += f"""
                <tr>
                    <td style="padding:10px 14px;border-bottom:1px solid #eee;">
                        <span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:{color};margin-right:8px;"></span>{name}
                    </td>
                    <td style="padding:10px 14px;border-bottom:1px solid #eee;font-family:'JetBrains Mono',monospace;">{mse:.6f}</td>
                    <td style="padding:10px 14px;border-bottom:1px solid #eee;font-family:'JetBrains Mono',monospace;">{psnr:.4f} dB</td>
                    <td style="padding:10px 14px;border-bottom:1px solid #eee;color:{'#10b981' if match else '#ef4444'};font-weight:600;">{badge}</td>
                </tr>"""
            st.markdown(f"""
            <div style="background:white;border:1px solid #e5e7eb;border-radius:14px;overflow:hidden;box-shadow:0 2px 8px rgba(17,17,26,0.05);">
                <table style="width:100%;border-collapse:collapse;font-size:13.5px;">
                    <thead>
                        <tr style="background:#faf5ff;">
                            <th style="text-align:left;padding:10px 14px;font-size:11px;color:#7c3aed;">TECHNIQUE</th>
                            <th style="text-align:left;padding:10px 14px;font-size:11px;color:#7c3aed;">MSE</th>
                            <th style="text-align:left;padding:10px 14px;font-size:11px;color:#7c3aed;">PSNR</th>
                            <th style="text-align:left;padding:10px 14px;font-size:11px;color:#7c3aed;">EXTRACTION</th>
                        </tr>
                    </thead>
                    <tbody>{rows_html}</tbody>
                </table>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### 📊 PSNR comparison")
            max_psnr = max(psnr for _, (_, _, psnr, _) in results.items()) or 1
            bars_html = ""
            for name, (_, _, psnr, _) in results.items():
                color = TECH_COLORS.get(name, "#7c3aed")
                pct = round(psnr / max_psnr * 100, 1)
                bars_html += f"""
                <div style="margin-bottom:14px;">
                    <div style="display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:5px;">
                        <span>{name}</span>
                        <span style="font-family:'JetBrains Mono',monospace;color:#6b7280;">{psnr:.2f} dB</span>
                    </div>
                    <div style="background:#f0f0f5;border-radius:5px;height:10px;overflow:hidden;">
                        <div style="width:{pct}%;height:100%;border-radius:5px;background:{color};"></div>
                    </div>
                </div>"""
            st.markdown(f"""
            <div style="background:white;border:1px solid #e5e7eb;border-radius:14px;padding:18px 20px;box-shadow:0 2px 8px rgba(17,17,26,0.05);">{bars_html.strip()}
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### 📦 Capacity (Section IV.C)")
            cap = calculate_capacity(cover_img)
            c1, c2, c3 = st.columns(3)
            c1.metric("Image size", f"{cover_img.size[0]}×{cover_img.size[1]}")
            c2.metric("Bits per pixel", cap["bits_per_pixel"])
            c3.metric("Max capacity", f"{cap['total_bytes']:,} bytes")

            st.markdown("#### 🔬 Effect on pixel values (Fig. 5/6/8/9 style)")
            plot_col1, plot_col2 = st.columns(2)
            if "LSB" in results:
                fig1 = plot_lsb_effect(cover_img, results["LSB"][0], os.path.join(TMP_DIR, "effect_lsb.png"))
                plot_col1.image(fig1, caption="Effect of LSB Technique on Image", use_container_width=True)
            if "R-Channel + RSA" in results:
                fig2 = plot_channel_effect(cover_img, results["R-Channel + RSA"][0], os.path.join(TMP_DIR, "effect_rsa.png"))
                plot_col2.image(fig2, caption="Effect of RSA Technique on Image", use_container_width=True)
            st.caption(
                "LSB points hug the diagonal (value changes by at most 1); R-Channel + RSA "
                "points scatter further away, since the whole byte is replaced with a cipher "
                "value -- visually matching the higher MSE seen above."
            )

st.sidebar.header("About")
st.sidebar.markdown(f"""
<div style="font-size:13.5px;line-height:1.8;">
<span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:{TECH_COLORS['LSB']};margin-right:8px;"></span><b>LSB</b> — hides bits in the least significant bit of each pixel channel<br>
<span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:{TECH_COLORS['R-Channel + RSA']};margin-right:8px;"></span><b>R-Channel + small RSA</b> — the paper's original method (Sec. III.B.1)<br>
<span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:{TECH_COLORS['RSA + LSB']};margin-right:8px;"></span><b>RSA (secure) + LSB</b> — real RSA encryption combined with LSB (improved)
</div>
""", unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.caption(
    "Keys generated in this dashboard live only for the current browser session "
    "and reset if the app restarts."
)
