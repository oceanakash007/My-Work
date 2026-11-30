# Car Detection and Classification (Computer Vision Capstone)

**Topic:** Locate cars in images and identify their make/model/year with classification and object-detection models.

End-to-end capstone on fine-grained car recognition over 196 car make/model/year classes. Milestone 1 covers data import, mapping images to classes and bounding boxes, visualising annotations and baseline CNNs. The final notebook adds transfer learning, an R-CNN based detector, a simplified YOLO detector, and saving and reloading the trained models.

`images/` holds result screenshots: data exploration (1.x) and model training and detection results (2.x).

## Pipeline

```mermaid
flowchart LR
  A["Road-scene images"] --> B["Pre-process & anchor boxes"]
  B --> C["YOLO detection"]
  C --> D["Non-max suppression"]
  D --> E["Evaluate"]
  E --> F["Annotated results"]
```

## Techniques

- Bounding-box annotation handling
- CNN classifiers and transfer learning
- R-CNN based object detection
- Simplified YOLO detection
- Model serialisation

## Files

- `car_detection_final.ipynb`
- `car_detection_milestone1.ipynb`
- `images/`: result figures

## Data

**Stanford Cars** dataset (196 classes, train/test images with bounding-box annotations; available from Stanford / Kaggle). Images and trained model files (100 MB+) are not included.

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.

## Results

![1.1.a](images/1.1.a.png)
![1.2.a](images/1.2.a.png)
![1.4.a](images/1.4.a.png)
![2.1.a](images/2.1.a.png)
![2.2.d_yolo](images/2.2.d_yolo.png)
