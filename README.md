# CatScan AI — AI-Powered Cat Detection System

A responsive image-analysis application that uses a pretrained Ultralytics YOLO26n model to detect and count cats. Upload a JPG or PNG, adjust the confidence threshold, and view confidence scores and annotated bounding boxes. Detection history is stored in SQLite; original uploads are not retained.

## Problem statement and objectives

Finding cats in images by hand is slow and subjective. This project provides a small, usable web application that:

- Accepts and validates image uploads.
- Detects cats with pretrained COCO class ID `15` (all non-cat classes are ignored).
- Reports the count, per-cat confidence, bounding-box coordinates, and an annotated image.
- Clearly qualifies a negative result: failure to detect a cat does not prove that none is present.
- Keeps recent result metadata in SQLite without saving the uploaded original image.

## Technologies

- **Frontend:** HTML5, CSS3, JavaScript (responsive static dashboard; small Node.js deployment build)
- **API:** Python 3.10+, FastAPI, Uvicorn, Pydantic
- **Vision:** Ultralytics YOLO26n, OpenCV, Pillow, NumPy
- **History:** SQLite
- **Optional dataset:** Oxford-IIIT Pet via `torchvision`

## Architecture

```text
Browser (/app/) ── multipart image + confidence ──> FastAPI (/detect)
                                                   ├── validate bytes and decode image
                                                   ├── YOLO26n inference (cat class only)
                                                   ├── annotate and save result image
                                                   └── JSON detection response
Browser ── POST /history ──> SQLite metadata
Browser ── GET /results/{filename} ──> annotated image
```

The model is loaded once during FastAPI startup from the committed `models/yolo26n.pt` file and uses CUDA when available, otherwise CPU. Dataset downloads are optional and are not used by inference. Oxford-IIIT Pet annotations are breed categories, not full-cat bounding boxes.

## Project structure

```text
cat_detection_system/
├── backend/
│   ├── config.py
│   ├── database.py
│   ├── detector.py
│   ├── image_processing.py
│   ├── main.py
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── style.css
├── datasets/oxford_iiit_pet/
├── models/
├── results/
├── uploads/
├── download_dataset.py
├── run.py
└── README.md
```

The required `models/yolo26n.pt` inference weights are included in version control so Render can start with the actual model. Downloaded datasets, SQLite history, temporary uploads, generated results, and caches are excluded.

## Installation and launch (Windows PowerShell)

Run commands from the `cat_detection_system` project directory:

```powershell
cd C:\path\to\cat_detection_system
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run.py
```

Open **http://127.0.0.1:8000/app/**. The first launch may take longer: the pretrained `yolo26n.pt` weights are downloaded automatically if needed. To use local environment overrides, copy `.env.example` to `.env`; `run.py` loads it automatically. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` instead of activating the environment.

The API also serves its interactive documentation at **http://127.0.0.1:8000/docs**. To start Uvicorn directly from the project root:

```powershell
python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```

## Production deployment (Render)

The FastAPI backend is deployed separately from the plain HTML/CSS/JavaScript frontend. The Render Blueprint is in `render.yaml`; it runs from the repository root, installs `backend/requirements.txt`, runs `main:app` with `backend/` on the import path, binds to `0.0.0.0`, reads Render's `PORT`, and checks `/health`.

The Blueprint provisions a Standard web service and a 1 GB persistent disk. Both are paid Render resources. The disk keeps SQLite history and generated result images available across restarts/deploys; model weights are shipped with the source, and temporary upload staging stays under `/tmp`. Do not deploy this Blueprint until you have reviewed and approved Render's current charges. If you choose a free service without a persistent disk, SQLite history and result files may be lost when the service restarts or redeploys.

To deploy, connect the GitHub repository in Render and create a Blueprint instance from `render.yaml`. The committed YOLO26n weights are loaded from `models/yolo26n.pt`; they are not downloaded to an empty persistent disk. The disk keeps SQLite history and generated result images between deploys. Set the Blueprint's `ALLOWED_ORIGINS` environment variable to the exact Vercel production origin (and any custom domain), comma-separated if there is more than one. `/health` returns HTTP 503 until the real model has loaded and HTTP 200 only when it is ready.

## Static frontend deployment (Vercel)

The frontend is a static site in `frontend/`. `frontend/vercel.json` builds only that folder into `frontend/dist`; it does not include or expose `backend/main.py` as a Vercel Function. In Vercel, import the repository and set:

- **Root Directory:** `frontend`
- **Framework Preset:** `Other`
- **Build Command:** `node build.js`
- **Output Directory:** `dist`
- **Install Command:** leave blank/default (the build uses Node.js built-ins only)

Set the Vercel environment variable `CAT_DETECTION_API_URL` to the Render backend's HTTPS origin, without a trailing slash. Add it for the Production environment (and Preview too, if preview deployments should use that backend), then redeploy. The build script writes this value to a generated `config.js`; it is not embedded in the source files. A Vercel build fails clearly if this variable is missing rather than deploying a site whose API requests cannot reach the separate backend.

In Render, set `ALLOWED_ORIGINS` to the exact deployed Vercel origin so browser requests pass CORS checks. Use comma-separated exact origins for a custom domain and production Vercel domain. Do not use `*` for a credentialed or public deployment. The local FastAPI mount continues to use the source `frontend/config.js`, whose empty base URL keeps local requests same-origin.

After making deployment changes, include the required model weights when staging and push the branch connected to Render and Vercel:

```powershell
git add .gitignore README.md render.yaml backend frontend models/yolo26n.pt
git commit -m "Fix Render and Vercel deployment configuration"
git push origin main
```

### Optional Oxford-IIIT Pet dataset

The application works without this dataset. To download both trainval and test splits and write a `labels.csv` index:

```powershell
python download_dataset.py
```

Images are stored under `datasets\oxford_iiit_pet\`; the downloader uses torchvision's existing-file checks so a valid download is reused. It prints a clear error and exits nonzero if the download fails. The category labels describe pet breeds; do not treat them as cat bounding boxes or use them as full-object detection annotations.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | API status and links |
| `GET` | `/health` | Model, database, and upload limit status |
| `POST` | `/detect` | Analyze `file` (multipart); optional form field `confidence` from `0.05` to `0.95` |
| `GET` | `/results/{filename}` | Retrieve a generated result image |
| `POST` | `/history` | Save a detection record |
| `GET` | `/history?limit=20` | List recent records |
| `GET` | `/history/{record_id}` | Get a record |
| `DELETE` | `/history/{record_id}` | Delete a record and its generated image |

Example request:

```powershell
curl.exe -F "file=@C:\path\to\cat.jpg" -F "confidence=0.25" http://127.0.0.1:8000/detect
```

Successful detection responses include `cat_present`, `total_cats`, cat-only `detections` with confidence and pixel `bounding_box`, `original_image`, `processed_image`, `confidence_threshold`, and inference metadata. A negative result has `cat_present: false`, `total_cats: 0`, and saves an unmodified result image.

Example response shape:

```json
{
  "success": true,
  "cat_present": true,
  "total_cats": 1,
  "detections": [
    {
      "class_id": 15,
      "class_name": "cat",
      "confidence": 0.95,
      "bounding_box": { "x1": 100, "y1": 120, "x2": 350, "y2": 400 }
    }
  ],
  "original_image": "cat.jpg",
  "processed_image": "detected_<unique-id>.jpg"
}
```

`/detect` does not automatically create a history record. The frontend saves successful results via `POST /history`. History stores filenames and result metadata, not original image bytes.

## Testing

Check backend and model status:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Test a valid image with the curl command above, then open the returned `processed_image` at `http://127.0.0.1:8000/results/{processed_image}`. The dashboard can also be used to drag-and-drop an image, change the confidence threshold, compare source and annotated images, and revisit saved results.

For manual model checks, use a small set of images containing one cat, several cats, only dogs, people, other animals, and no animals. Verify that only cats are returned, counts equal the number of returned boxes, and a negative result is treated as “not detected” rather than proof of absence. Also try a non-image file, a truncated/corrupted image, an empty file, an unsupported extension, and an image larger than 10 MB; these should return a client error without exposing server paths. Model output can vary with image quality, object size, occlusion, and confidence threshold.

## Security and operating limits

- Uploads are limited to 10 MB, JPG/JPEG/PNG extensions and MIME types, verified image content, and bounded image dimensions/pixels.
- Filenames are sanitized; generated-result paths are restricted to the results directory.
- Upload staging files are removed after processing, and originals are not persisted.
- Unexpected errors are logged server-side and returned without stack traces or local paths.
- This local-development configuration binds to loopback by default. Review CORS, authentication, rate limiting, storage retention, and model download policy before exposing it publicly.

## Future enhancements

- Add authenticated users and paginated history.
- Add batch inference and exportable detection summaries.
- Add configurable retention and scheduled cleanup of generated results.
- Add optional GPU and deployment profiles.
- Evaluate model performance on a separately curated, correctly annotated cat-detection benchmark.
