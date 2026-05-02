"""
app.py
============================================================
Streamlit front-end for the Trailer Graphics Analyzer.

This is a clean, single-page web app for non-technical users.
The user uploads a trailer image, sees the annotated result and
business summary, and may optionally download a structured JSON
file with all detections and measurements.

Run with:
    streamlit run app.py

Browser opens automatically at http://localhost:8501
"""

import io
import json
import os
import tempfile

import streamlit as st
from PIL import Image

from pipeline import run_full_pipeline


# ============================================================
# Page configuration
# ============================================================
st.set_page_config(
    page_title="Trailer Graphics Analyzer",
    page_icon="🚛",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# Custom CSS for a slightly more polished look
# ============================================================
st.markdown("""
<style>
    .big-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1f3864;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #595959;
        margin-bottom: 2rem;
    }
    .result-card {
        background: #f5f8fc;
        border-left: 4px solid #2e75b6;
        padding: 1rem 1.2rem;
        border-radius: 4px;
        margin-bottom: 1rem;
    }
    .single-item-tag {
        display: inline-block;
        background: #d4edda;
        color: #155724;
        padding: 0.3rem 0.8rem;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.95rem;
    }
    .set-of-items-tag {
        display: inline-block;
        background: #fff3cd;
        color: #856404;
        padding: 0.3rem 0.8rem;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Header
# ============================================================
st.markdown('<div class="big-header">🚛 Trailer Graphics Analyzer</div>',
            unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload a truck image to detect logo graphics, '
            'measure the printable canvas, and classify the design as a Single Item '
            'or a Set of Items.</div>', unsafe_allow_html=True)


# ============================================================
# Session state — persist results across reruns
# ============================================================
if 'results' not in st.session_state:
    st.session_state.results = None
if 'uploaded_filename' not in st.session_state:
    st.session_state.uploaded_filename = None


# ============================================================
# Upload widget
# ============================================================
uploaded = st.file_uploader(
    "📁 Upload a trailer image (JPG / PNG)",
    type=['jpg', 'jpeg', 'png'],
    help="Image must show the DOT red/white tape clearly. "
         "HD-resolution, front-facing or side-view photos work best."
)

# Sidebar option for advanced users — leave it minimal
with st.sidebar:
    st.subheader("⚙️ Options")
    do_bg_removal = st.checkbox(
        "Remove image background",
        value=True,
        help="Uses rembg to isolate the truck on a black canvas. "
             "First run downloads ~170 MB. Subsequent runs are fast."
    )
    st.caption("Untick if your image is already clean / has no background clutter.")


# ============================================================
# Run analysis when user uploads + clicks the button
# ============================================================
if uploaded is not None:
    # Save the upload to a temp file so OpenCV can read it
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1])
    tmp.write(uploaded.read())
    tmp.flush()
    tmp_path = tmp.name
    tmp.close()

    col_preview, col_action = st.columns([3, 1])
    with col_preview:
        st.image(Image.open(tmp_path), caption=f"📷 {uploaded.name}",
                 use_container_width=True)
    with col_action:
        st.write("")
        st.write("")
        run_clicked = st.button("▶️ Run Analysis", type="primary", use_container_width=True)

    if run_clicked:
        # Run the pipeline with a Streamlit progress indicator
        with st.spinner("Analyzing image …"):
            progress = st.progress(0.0)
            status = st.empty()

            steps_total = 11.0
            current = [0]
            def cb(msg):
                current[0] += 1
                status.text(f"Step {current[0]}/{int(steps_total)}: {msg}")
                progress.progress(min(current[0] / steps_total, 1.0))

            try:
                results = run_full_pipeline(
                    tmp_path,
                    image_filename=uploaded.name,
                    do_bg_removal=do_bg_removal,
                    progress_callback=cb,
                )
                st.session_state.results = results
                st.session_state.uploaded_filename = uploaded.name
                progress.empty()
                status.empty()
            except Exception as e:
                progress.empty()
                status.empty()
                st.error(f"❌ Analysis failed: {e}")
                st.info("💡 Tips:\n"
                        "- Make sure the red and white DOT tape is clearly visible\n"
                        "- Try a higher-resolution image\n"
                        "- Try toggling background removal on/off in the sidebar")


# ============================================================
# Display results
# ============================================================
if st.session_state.results is not None:
    r = st.session_state.results
    cl = r['classification_result']
    lm = r['logo_measurements']
    cd = r['canvas_dims']

    st.markdown("---")
    st.subheader("📊 Analysis Result")

    # Final annotated image
    st.image(r['final_image_rgb'],
             caption=f"Annotated trailer — {cl['classification']}",
             use_container_width=True)

    # Classification banner
    if cl['classification'] == "SINGLE_ITEM":
        st.markdown('<span class="single-item-tag">✅ SINGLE ITEM</span>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<span class="set-of-items-tag">📦 SET OF ITEMS</span>',
                    unsafe_allow_html=True)

    st.markdown("")

    # Summary metrics in columns
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Classification", cl['classification'].replace('_', ' '))
    with col2:
        st.metric("Number of Decals", cl['final_num_items'])
    with col3:
        st.metric("Coverage", f"{lm['items_to_canvas_pct']:.1f}%",
                  help=f"Threshold for SINGLE_ITEM: {cl['threshold_pct']:.0f}%")
    with col4:
        st.metric("Calibration", f"{r['calibration']['pixels_per_inch']:.2f} px/in")

    col5, col6, col7 = st.columns(3)
    with col5:
        st.metric("Canvas Area", f"{cd['area_sq_ft']:.2f} sq ft")
    with col6:
        st.metric("Graphic Area", f"{cl['final_graphic_area_sq_ft']:.2f} sq ft")
    with col7:
        st.metric("Canvas Size",
                  f"{cd['width_ft']:.1f} × {cd['height_ft']:.1f} ft")

    # Reasoning + recommendation
    st.markdown(f"""
    <div class="result-card">
        <strong>📝 Reasoning:</strong> {cl['reasoning']}<br><br>
        <strong>🏭 Manufacturing Recommendation:</strong> {cl['recommendation']}
    </div>
    """, unsafe_allow_html=True)

    # Per-item table for SET_OF_ITEMS
    if cl['classification'] == "SET_OF_ITEMS":
        with st.expander("📋 Per-item breakdown", expanded=True):
            rows = []
            for item in lm['items_detail']:
                rows.append({
                    "Item": item['id'],
                    "Width (in)": round(item['w_in'], 2),
                    "Height (in)": round(item['h_in'], 2),
                    "Area (sq in)": round(item['area_sq_in'], 2),
                    "Area (sq ft)": round(item['area_sq_ft'], 3),
                })
            st.dataframe(rows, use_container_width=True, hide_index=True)

    # ============================================================
    # JSON download — only generated on demand
    # ============================================================
    st.markdown("---")
    st.subheader("📥 Download Machine-Readable Output")

    want_json = st.radio(
        "Do you want to download a structured JSON file with all detections and measurements?",
        ("No, just show me the result", "Yes, generate JSON file"),
        index=0,
    )

    if want_json == "Yes, generate JSON file":
        json_str = json.dumps(r['json_payload'], indent=2)
        out_name = (os.path.splitext(st.session_state.uploaded_filename or "trailer")[0]
                    + "_analysis.json")
        st.download_button(
            label="⬇️ Download JSON",
            data=json_str,
            file_name=out_name,
            mime="application/json",
            type="primary",
        )
        with st.expander("Preview JSON content"):
            st.code(json_str, language="json")
    else:
        st.caption("JSON generation skipped — toggle the option above if you need it.")
