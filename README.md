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

- **Frontend:** HTML5, CSS3, JavaScript (responsive dashboard; no frontend build step)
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

The model is loaded lazily at application startup and downloaded by Ultralytics when weights are not present in `models/`. The Oxford-IIIT Pet download is optional and is not used to train YOLO. Its annotations are breed categories, not full-cat bounding boxes.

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

Runtime model weights, downloaded data, SQLite history, temporary uploads, and generated results are excluded from version control.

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

This project serves the HTML/CSS/JavaScript dashboard and API from one FastAPI service, so the browser uses same-origin relative API paths and needs no hardcoded production URL or separate Vercel deployment. The Render Blueprint is in `render.yaml`; it uses the project-root `requirements.txt`, runs `main:app` with `backend/` on the import path, binds to `0.0.0.0`, reads Render's `PORT`, and checks `/health`.

The Blueprint provisions a Standard web service and a 1 GB persistent disk. Both are paid Render resources. The disk keeps SQLite history, model weights, and generated result images available across restarts/deploys; temporary upload staging stays under `/tmp`. Do not deploy this Blueprint until you have reviewed and approved Render's current charges. If you choose a free service without a persistent disk, SQLite history and result files may be lost when the service restarts or redeploys.

To deploy, push this folder to a GitHub repository you control, connect that repository in Render, and create a Blueprint instance from `render.yaml`. The first deploy downloads YOLO26n weights onto the persistent disk. After Render reports the service healthy, open the service's `/app/` page and `/docs`; confirm `/health` reports `model.loaded: true`. The dashboard is hosted on the same origin as the API, so no additional production CORS origin is required. The local CORS defaults are for development only.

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
