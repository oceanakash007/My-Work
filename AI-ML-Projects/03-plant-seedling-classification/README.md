# Plant Seedling Classification (SVM vs DNN vs CNN)

**Topic:** Identify the species of a plant seedling from a photo, comparing classical ML with deep learning.

Classifies images of 12 plant-seedling species. The same image data is used to compare a Support Vector Machine, a fully connected neural network and a convolutional neural network. In this run the CNN reached about 87% accuracy, compared with about 56% for the DNN and 45% for the SVM.

## Pipeline

```mermaid
flowchart LR
  A["Public data"]
  B["Image preprocessing and resizing"]
  C["SVM on flattened pixels"]
  D["Dense neural network (Keras)"]
  E["Evaluate"]
  F["Results"]
  A --> B
  B --> C
  C --> D
  D --> E
  E --> F
```

## Techniques

- Image preprocessing and resizing
- SVM on flattened pixels
- Dense neural network (Keras)
- Convolutional neural network (Keras)
- Model comparison

## Files

- `plant_seedling_classification.ipynb`

## Data

**Plant Seedlings Classification** dataset (Aarhus University Signal Processing group; available on Kaggle), 12 species. About 1.7 GB, so not included.

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.
