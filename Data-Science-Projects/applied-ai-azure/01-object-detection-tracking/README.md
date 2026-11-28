# Object Detection and Tracking with Azure AI Vision

**Topic:** Detect and track objects in images and video using a cloud vision API.

Sends images and video frames to the Azure AI Vision object-detection API, draws the returned bounding boxes with OpenCV, and tracks simple performance metrics across frames.

## Techniques

- Azure AI Vision REST API
- OpenCV drawing and video capture
- matplotlib

## Files

- `object_detection_azure.ipynb`

## Data

Your own test images / video.

## How to run

Create an Azure AI Vision resource and set `AZURE_VISION_KEY` as an environment variable. Replace `<YOUR_AZURE_VISION_ENDPOINT>` in the notebook with your endpoint.
