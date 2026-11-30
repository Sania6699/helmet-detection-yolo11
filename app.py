import io
import os
import time
from collections import Counter

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

st.set_page_config(page_title="Helmet check", page_icon="🪖", layout="wide")

MODEL_PATH = "best.pt"
SAMPLE_DIR = os.path.join("helmet_data", "test", "images")

# class name -> (label shown to people, colour used on photo and legend)
CLASSES = {
    "Helmet": ("Helmet", "#1B8A4B"),
    "NHelmet": ("No helmet", "#D7263D"),
    "Motorbike": ("Motorbike", "#2F6FDE"),
    "PNumber": ("Number plate", "#C2570C"),
}

# (caption, start of file name) for the example photos
EXAMPLES = [
    ("Rider and passenger", "15_jpg"),
    ("Busy road", "mudik_20170607_110326_jpg"),
    ("Many riders", "525_jpg"),
    ("Two helmets", "BikesHelmets239_png"),
    ("Rider without a helmet", "tidak-memakai-helm45_jpg"),
    ("No-helmet example", "train-no-helmet-428-_jpg"),
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Barlow:wght@400;500;600&display=swap');
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.4rem; max-width: 1280px;}
.stApp p, .stApp label {font-family: 'Barlow', 'Segoe UI', sans-serif;}
.stApp h1, .stApp h2, .stApp h3 {font-family: 'Barlow Condensed', 'Arial Narrow', sans-serif; font-weight: 700; letter-spacing: 0.2px;}

.hero {background: #F7C600; color: #1C2127; border-radius: 22px; padding: 30px 38px; margin-bottom: 26px;
       box-shadow: inset 0 0 0 4px #F7C600, inset 0 0 0 7px #1C2127;}
.hero-title {font-family: 'Barlow Condensed', 'Arial Narrow', sans-serif; font-weight: 700; font-size: 52px; line-height: 1.02; margin: 0 0 10px 0;}
.hero-sub {font-family: 'Barlow', 'Segoe UI', sans-serif; font-size: 18px; line-height: 1.45; max-width: 62ch; margin: 0;}

.sign {display: flex; align-items: center; gap: 22px; border-radius: 20px; padding: 22px 28px; margin-bottom: 18px; flex-wrap: wrap;}
.sign-num {font-family: 'Barlow Condensed', 'Arial Narrow', sans-serif; font-weight: 700; font-size: 92px; line-height: 0.9;}
.sign-title {font-family: 'Barlow Condensed', 'Arial Narrow', sans-serif; font-weight: 700; font-size: 32px; line-height: 1.05;}
.sign-sub {font-family: 'Barlow', 'Segoe UI', sans-serif; font-size: 16px; margin-top: 4px;}
.sign.violation {background: #D7263D; color: #FFFFFF; box-shadow: inset 0 0 0 4px #D7263D, inset 0 0 0 7px #FFFFFF;}
.sign.clear {background: #1B8A4B; color: #FFFFFF; box-shadow: inset 0 0 0 4px #1B8A4B, inset 0 0 0 7px #FFFFFF;}
.sign.none {background: #E9ECEF; color: #1C2127; box-shadow: inset 0 0 0 4px #E9ECEF, inset 0 0 0 7px #1C2127;}

.panel {background: #F1F3F5; color: #1C2127; border-radius: 14px; padding: 6px 18px; margin-bottom: 14px; font-family: 'Barlow', 'Segoe UI', sans-serif;}
.row {display: flex; align-items: center; gap: 12px; padding: 11px 0; border-bottom: 1px solid #D5DADF; font-size: 17px;}
.row:last-child {border-bottom: none;}
.swatch {width: 16px; height: 16px; border-radius: 4px; flex: none;}
.row-name {flex: 1;}
.row-count {font-family: 'Barlow Condensed', 'Arial Narrow', sans-serif; font-weight: 700; font-size: 30px; line-height: 1;}
.fact {padding: 9px 0; border-bottom: 1px solid #D5DADF; font-size: 15px; line-height: 1.35;}
.fact:last-child {border-bottom: none;}
.fact b {font-family: 'Barlow Condensed', 'Arial Narrow', sans-serif; font-size: 22px;}
.note {font-family: 'Barlow', 'Segoe UI', sans-serif; font-size: 14px; opacity: 0.75; margin-top: 8px;}
.speed {font-family: 'Barlow', 'Segoe UI', sans-serif; font-size: 15px; opacity: 0.8; margin: 2px 0 14px 0;}
</style>
"""


@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


@st.cache_data
def make_thumb(path):
    img = ImageOps.exif_transpose(Image.open(path).convert("RGB"))
    return ImageOps.fit(img, (320, 320))


def find_examples():
    """Return [(caption, full path)] for example photos that exist on disk."""
    if not os.path.isdir(SAMPLE_DIR):
        return []
    files = sorted(os.listdir(SAMPLE_DIR))
    found = []
    for caption, base in EXAMPLES:
        for f in files:
            if f.split(".rf.")[0] == base:
                found.append((caption, os.path.join(SAMPLE_DIR, f)))
                break
    return found


def get_font(size):
    for name in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_detections(image, dets, show_labels):
    out = image.copy()
    draw = ImageDraw.Draw(out)
    short = min(out.size)
    stroke = max(2, round(short / 220))
    font = get_font(max(13, round(short / 40)))
    for d in dets:
        label, color = CLASSES.get(d["name"], (d["name"], "#444444"))
        x1, y1, x2, y2 = d["box"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)
        if show_labels:
            text = label + " " + str(round(d["conf"] * 100)) + "%"
            l, t, r, b = draw.textbbox((0, 0), text, font=font)
            tw, th = r - l, b - t
            pad = 4
            top = y1 - th - 2 * pad
            if top < 0:
                top = y1
            draw.rectangle([x1, top, x1 + tw + 2 * pad, top + th + 2 * pad], fill=color)
            draw.text((x1 + pad - l, top + pad - t), text, fill="#FFFFFF", font=font)
    return out


def sign_html(kind, big, title, sub):
    return ('<div class="sign ' + kind + '"><div class="sign-num">' + str(big) + '</div><div>'
            '<div class="sign-title">' + title + '</div><div class="sign-sub">' + sub + '</div></div></div>')


def legend_html(counts):
    rows = ""
    for key, (label, color) in CLASSES.items():
        rows += ('<div class="row"><span class="swatch" style="background:' + color + '"></span>'
                 '<span class="row-name">' + label + '</span>'
                 '<span class="row-count">' + str(counts.get(key, 0)) + '</span></div>')
    return '<div class="panel">' + rows + '</div>'


def facts_html():
    items = [
        ("0.90", "mAP50 on 152 photos the model never saw"),
        ("49 ms", "per photo on a laptop CPU, about 20 photos a second"),
        ("3,687", "public photos in the training data"),
    ]
    rows = "".join('<div class="fact"><b>' + big + '</b><br>' + text + '</div>' for big, text in items)
    return '<div class="panel">' + rows + '</div>'


# ------------------------------------------------------------------ page
st.markdown(CSS, unsafe_allow_html=True)

if not os.path.exists(MODEL_PATH):
    st.error("Could not find " + MODEL_PATH + ". Put best.pt in the same folder as app.py and restart the app.")
    st.stop()

model = load_model()

with st.sidebar:
    st.markdown("### Settings")
    conf = st.slider(
        "Detection threshold", 0.05, 0.95, 0.25, 0.05,
        help="Higher shows fewer, more certain detections. Lower finds more, but adds false alarms.",
    )
    show_labels = st.toggle("Show labels on the photo", value=True)
    st.markdown("### About the model")
    st.markdown(facts_html(), unsafe_allow_html=True)
    st.markdown('<div class="note">Student prototype. Do not use it to enforce traffic law.</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="hero"><div class="hero-title">Helmet check for motorcycle riders</div>'
    '<p class="hero-sub">Choose a photo and the model marks every rider, helmet, bike and number plate it finds. '
    'A rider without a helmet is flagged as a violation.</p></div>',
    unsafe_allow_html=True,
)

tab_examples, tab_upload = st.tabs(["Example photos", "Upload a photo"])

with tab_examples:
    examples = find_examples()
    if not examples:
        st.info("Example photos were not found. Use the Upload a photo tab instead.")
    else:
        cols = st.columns(len(examples))
        for col, (caption, path) in zip(cols, examples):
            col.image(make_thumb(path), use_container_width=True)
            if col.button(caption, key="ex_" + path, use_container_width=True):
                st.session_state["source"] = "example"
                st.session_state["example_path"] = path

with tab_upload:
    uploaded = st.file_uploader("Drag a photo here or browse", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        upload_key = uploaded.name + ":" + str(uploaded.size)
        if st.session_state.get("upload_key") != upload_key:
            st.session_state["upload_key"] = upload_key
            st.session_state["source"] = "upload"

image = None
if st.session_state.get("source") == "upload" and uploaded is not None:
    image = ImageOps.exif_transpose(Image.open(uploaded).convert("RGB"))
elif st.session_state.get("source") == "example" and st.session_state.get("example_path"):
    image = ImageOps.exif_transpose(Image.open(st.session_state["example_path"]).convert("RGB"))

if image is None:
    st.markdown("&nbsp;")
    st.markdown("#### Pick an example photo above to see the result here")
    st.caption("You can also upload your own photo of a motorcycle rider.")
else:
    started = time.perf_counter()
    result = model(image, conf=conf, imgsz=640, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - started) * 1000

    dets = []
    for box in result.boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        dets.append({
            "name": model.names[int(box.cls[0])],
            "conf": float(box.conf[0]),
            "box": (x1, y1, x2, y2),
        })
    counts = Counter(d["name"] for d in dets)
    n_no = counts.get("NHelmet", 0)
    n_yes = counts.get("Helmet", 0)

    annotated = draw_detections(image, dets, show_labels)

    st.markdown("---")
    col_img, col_info = st.columns([3, 2], gap="large")

    with col_img:
        view = st.radio("View", ["Detections", "Original"], horizontal=True, label_visibility="collapsed")
        st.image(annotated if view == "Detections" else image, use_container_width=True)

    with col_info:
        if n_no > 0:
            who = "rider without a helmet" if n_no == 1 else "riders without a helmet"
            st.markdown(sign_html("violation", n_no, who, "Flagged as a helmet violation"), unsafe_allow_html=True)
        elif n_yes > 0:
            st.markdown(sign_html("clear", n_yes, "helmets found", "No rider without a helmet"), unsafe_allow_html=True)
        else:
            st.markdown(
                sign_html("none", 0, "riders found", "Try a lower threshold or a clearer photo"),
                unsafe_allow_html=True,
            )

        st.markdown(legend_html(counts), unsafe_allow_html=True)
        st.markdown('<div class="speed">Checked in ' + str(round(elapsed_ms)) + ' ms on this computer</div>', unsafe_allow_html=True)

        buffer = io.BytesIO()
        annotated.save(buffer, format="PNG")
        st.download_button("Save annotated photo", data=buffer.getvalue(), file_name="helmet_check.png", mime="image/png")

        if dets:
            with st.expander("See every detection"):
                table = pd.DataFrame([
                    {
                        "Object": CLASSES.get(d["name"], (d["name"], ""))[0],
                        "Confidence": str(round(d["conf"] * 100)) + "%",
                        "Box (x1, y1, x2, y2)": ", ".join(str(round(v)) for v in d["box"]),
                    }
                    for d in sorted(dets, key=lambda d: -d["conf"])
                ])
                st.dataframe(table, hide_index=True, use_container_width=True)