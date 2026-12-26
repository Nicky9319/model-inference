# YOLO26 pose on CPU (SVG and image upload)

```bash
docker compose up -d --build   # then open http://127.0.0.1:8087
docker compose down            # stop
```

- Page: drag and drop a file, paste an image (or SVG markup) with Ctrl+V, or click to choose one.
- Model: `yolo26x-pose` (17 COCO keypoints), pinned by sha256 and downloaded at build time.
- API: `POST /analyze?confidence=0.25&size=640` with the file as the body and its `Content-Type` (`image/svg+xml` for SVG).
- Bare line art is usually not detected. When nothing is found, the service retries on a filled silhouette of the outline and says so in `detected_on`. A silhouette has no face or interior detail, so check left/right and front/back by eye.
- Ultralytics code and models are AGPL-3.0; check the licence before using this in a product.
