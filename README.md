# SiteEdge AI — Construction Gate Material Verification

Lightweight Edge AI image classification and HTTP webhook alert microservice built with **MobileNetV2 (ONNX Runtime)**, **FastAPI**, and **Docker** under a strict **512 MB `HostConfig` RAM limit**.

## Key Features
- **Local Edge Inference:** Classifies incoming site materials (`aac_blocks`, `cement_bags`, `steel_rebars`) locally on CPU without streaming video to the cloud.
- **Confidence Gating:** Automatically holds uncertain predictions (`MANUAL_CHECK_REQUIRED`) and dispatches JSON alerts via HTTP `POST` only when confidence passes the threshold.
- **Memory-Safe Containerisation:** Enforces a hard `512 MB` memory cap (`--memory=512m`) to prevent OOM crashes on edge hardware.
- **Offline-Capable Dashboard:** Single-page UI with drag-and-drop testing, live latency readout, JSON payload inspector, and local gate activity log.

## Run with Docker
```bash
docker build -f Dockerfile.site -t site-edge-ai:v1 .
docker run -d --name site-edge -p 8002:8000 --memory=512m --memory-swap=512m site-edge-ai:v1
docker inspect -f "{{.HostConfig.Memory}}" site-edge
# Output: 536870912 (512 MB)
docker inspect -f "{{.HostConfig.Memory}}" site-edge
# Output: 536870912 (512 MB)
Refresh `[https://github.com/akashthite108/site-edge-ai](https://github.com/akashthite108/site-edge-ai)` after that finishes—you'll have a clean file tree and a formatted README on the front page.
cd C:\Users\Admin\edge_retail

@'
# SiteEdge AI - Construction Gate Material Verification

Lightweight Edge AI image classification and HTTP webhook alert microservice built with **MobileNetV2 (ONNX Runtime)**, **FastAPI**, and **Docker** under a strict **512 MB `HostConfig` RAM limit**.

## Key Features
- **Local Edge Inference:** Classifies incoming site materials (`aac_blocks`, `cement_bags`, `steel_rebars`) locally on CPU without streaming video to the cloud.
- **Confidence Gating:** Automatically holds uncertain predictions (`MANUAL_CHECK_REQUIRED`) and dispatches JSON alerts via HTTP `POST` only when confidence passes the threshold.
- **Memory-Safe Containerisation:** Enforces a hard `512 MB` memory cap (`--memory=512m`) to prevent OOM crashes on edge hardware.
- **Offline-Capable Dashboard:** Single-page UI with drag-and-drop testing, live latency readout, JSON payload inspector, and local gate activity log.

## Run with Docker
~~~bash
docker build -f Dockerfile.site -t site-edge-ai:v1 .
docker run -d --name site-edge -p 8002:8000 --memory=512m --memory-swap=512m site-edge-ai:v1
~~~

Open `http://127.0.0.1:8002` in your browser.

## Verify HostConfig Memory Cap
~~~bash
docker inspect -f "{{.HostConfig.Memory}}" site-edge
# Output: 536870912 (512 MB)
~~~
