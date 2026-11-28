# Face Detection, Dataset Creation and Face Recognition

**Topic:** Detect faces and masks in images, build a face-metadata dataset, and recognise people from face embeddings.

Three-part computer-vision pipeline. (A) A face-mask segmentation model built on MobileNet in a U-Net style. (B) Faces detected in a folder of images with a Haar cascade and saved as a metadata table. (C) Face recognition on 100 identities: VGG-Face embeddings, distance metrics, PCA and an SVM classifier.

## Techniques

- Face mask segmentation with a pretrained CNN backbone
- Haar-cascade face detection (OpenCV)
- VGG-Face embeddings
- PCA and SVM classification

## Files

- `face_detection_recognition.ipynb`

## Data

`images.npy` face-mask annotation set; the **Pins Face Recognition** dataset (100 public figures, available on Kaggle); pretrained VGG-Face weights; and OpenCV's `haarcascade_frontalface_default.xml`. None of these are included (several GB).

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.
