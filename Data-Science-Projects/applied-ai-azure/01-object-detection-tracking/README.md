# Object Detection and Tracking with Azure AI Vision

**Topic:** Detect and track objects in images and video using a cloud vision API.

Sends images and video frames to the Azure AI Vision object-detection API, draws the returned bounding boxes with OpenCV, and tracks simple performance metrics across frames.

## Pipeline

```mermaid
flowchart LR
  A["Public data"]
  B["Azure AI Vision REST API"]
  C["OpenCV drawing and video capture"]
  D["matplotlib"]
  E["Evaluate"]
  F["Results"]
  A --> B
  B --> C
  C --> D
  D --> E
  E --> F
```


## Techniques

- Azure AI Vision REST API
- OpenCV drawing and video capture
- matplotlib

## Files

- `object_detection_azure.ipynb`

## Data

Your own test images / video.

## How to run

Create an Azure AI Vision resource, copy the repo-root `.env.example` to `.env`, and fill in `AZURE_VISION_KEY` and `AZURE_VISION_ENDPOINT`. Then load it (for example `pip install python-dotenv` and `%load_ext dotenv` / `%dotenv`) before running the cells.
