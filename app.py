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
from metrics import calculate_mse, calculate_psnr

st.set_page_config(page_title="Image Steganography Dashboard", page_icon="🖼️", layout="wide")

# Each browser session gets its own temp subfolder. Without this, every
# user's uploads/results would land in the same fixed filenames
# (streamlit_tmp/cover.png etc.) and overwrite each other if the app is
# ever shared with more than one person at a time.
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:12]
TMP_DIR = os.path.join("streamlit_tmp", st.session_state.session_id)
os.makedirs(TMP_DIR, exist_ok=True)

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

st.title("🖼️ Image Steganography Dashboard")
st.caption(
    "Implements *Data Hiding using Image Steganography* — Srivastava, Dixit, "
    "Srivastava (ISCON 2023): LSB substitution and RSA + R-Color Channel encoding."
)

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

            st.markdown("#### Performance comparison")
            table_rows = [
                {
                    "Technique": name,
                    "MSE": f"{mse:.6f}",
                    "PSNR (dB)": f"{psnr:.4f}",
                    "Match": "✅" if match else "❌",
                }
                for name, (stego, mse, psnr, match) in results.items()
            ]
            st.table(table_rows)

            st.markdown("#### PSNR comparison")
            st.bar_chart({name: psnr for name, (_, _, psnr, _) in results.items()})

st.sidebar.header("About")
st.sidebar.markdown(
    "- **LSB** — hides bits in the least significant bit of each pixel channel\n"
    "- **R-Channel + small RSA** — the paper's original method (Sec. III.B.1)\n"
    "- **RSA (secure) + LSB** — real RSA encryption combined with LSB (improved)"
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "Keys generated in this dashboard live only for the current browser session "
    "and reset if the app restarts."
)
