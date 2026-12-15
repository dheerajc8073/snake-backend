# Snake Detection Backend

FastAPI inference service for YOLOv8 snake detection across uploaded images and video clips.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Service banner |
| `GET` | `/health` | Readiness check (`200` when model is ready, `503` when model file is missing) |
| `GET` | `/model/info` | Model metadata, class labels, and GPU availability |
| `POST` | `/detect/image` | Run detection on an uploaded image (optional `conf` query param in `[0.0, 1.0]`) |
| `POST` | `/detect/video` | Sample up to 10 frames from an uploaded video and run detection |

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `SNAKE_MODEL_PATH` | `snake_model.pt` | Path to the YOLO weights file |
| `CONFIDENCE_THRESHOLD` | `0.40` | Default detection confidence threshold |
| `MAX_UPLOAD_MB` | `25` | Maximum upload size in megabytes |
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Server bind address and port |

## Local Development & Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
python app.py
pytest tests/ -v
```
