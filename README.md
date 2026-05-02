# Trailer Graphics Analyzer — Streamlit App

A clean web UI for the trailer graphics detection pipeline. Upload a truck
image, see the annotated result + business summary, and optionally download
a machine-readable JSON file.

## Files

- **app.py** — Streamlit front-end (UI only, no algorithm code)
- **pipeline.py** — All detection logic, ported verbatim from the notebook
- **requirements.txt** — Python dependencies

## Setup (one-time)

Make sure you have Python 3.10+ installed.

```bash
# Optional but recommended: create a virtual environment
python -m venv venv
# Activate it
#   Windows:    venv\Scripts\activate
#   Mac/Linux:  source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

The first time you run with background removal enabled, `rembg` will
download a ~170 MB model. This takes ~30 seconds. Subsequent runs are fast.

## Run the app

```bash
streamlit run app.py
```

Your browser will open automatically at **http://localhost:8501**.

## How to use

1. Click **Browse files** and upload a trailer image (JPG/PNG).
2. Click **Run Analysis**. Wait while the pipeline executes.
3. Review the annotated image, classification, and metrics.
4. Optionally click **Yes, generate JSON file** then **Download JSON**.

## Notes

- The image must show DOT red/white conspicuity tape clearly.
- HD-resolution, front-facing or side-view photos work best.
- Background removal is on by default. If your image is already clean, you
  can turn it off in the sidebar to make the analysis ~10 seconds faster.
- If the pipeline fails on an image, try the other background-removal setting
  or use a clearer photo.

## Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit: command not found` | Activate your venv, or run `python -m streamlit run app.py` |
| `rembg` install fails | `pip install rembg onnxruntime` separately. On Apple Silicon use `onnxruntime-silicon` instead. |
| Browser does not open | Visit http://localhost:8501 manually |
| "No red tape candidates detected" | The image must show the conspicuity tape. Try a different photo. |
