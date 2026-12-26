# YOLO object detection on CPU (SVG and image upload)

```bash
docker compose up -d --build   # then open http://127.0.0.1:8089
docker compose down            # stop
```

- Page: drag and drop a file, paste an image (or SVG markup) with Ctrl+V, or click to choose one.
- Models: `yoloe-26x-seg` (finds the comma-separated names you type, the default), `yoloe-26x-seg-pf` (prompt-free, thousands of names) and `yolo26x` (80 COCO classes), both pinned by sha256 and downloaded at build time.
- API: `POST /analyze?model=typed&names=person,bird&confidence=0.25&size=640&masks=1` (`masks=1` draws outlines and adds them to the JSON; YOLOE models only; `model` is `typed`, `everything` or `common`) with the file as the body and its `Content-Type`.
- Ultralytics code and models are AGPL-3.0; check the licence before using this in a product.
