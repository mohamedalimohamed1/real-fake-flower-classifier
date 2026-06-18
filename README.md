# FlowerGuard AI

FlowerGuard AI is a Python-based image classification project designed to detect whether flower product images are real photos or fake/AI-generated images.

The main purpose of this project is to support commercial websites, online flower shops, e-commerce platforms, and marketplace-style product listings. Product images can strongly affect customer trust, so this project focuses on helping users, sellers, or platform moderators identify whether a flower image appears to be authentic or artificially generated.

This repository contains the public source-code version of the project. Large datasets, trained model weights, generated visualizations, and local report outputs are intentionally excluded from GitHub and should remain local.

## Features

* Real vs fake/AI-generated flower image classification
* Deep learning model training workflow
* Desktop GUI for selecting an image and running prediction
* Local trained model loading for inference
* Dataset-based training and testing workflow
* Local visualization and evaluation output support

## Use Case

FlowerGuard AI is intended as a prototype for image authenticity checking in commercial and e-commerce environments.

Example use cases include:

* Checking whether flower product images are real or AI-generated
* Supporting quality control in online flower shops
* Helping marketplace platforms review suspicious product visuals
* Assisting sellers or moderators before publishing product images
* Helping users understand whether a product image may be artificial

This project is not a complete fraud detection system. It is a focused image-classification prototype for detecting real and fake/AI-generated flower images.

## Repository Contents

This GitHub repository includes only the public project files required to understand, install, and run the source code.

Included files:

```text
README.md
.gitignore
requirements.txt
training/model_training.py
UI/desktop_app.py
```

The repository includes:

* Training source code
* Desktop application source code
* Dependency list
* Git ignore rules
* Project documentation

The repository does not include:

* Dataset images
* Dataset archive files
* Trained model weights
* Generated plots
* Generated reports
* Local visualization outputs

These excluded files are kept locally because they are large, generated, or environment-specific.

## Technologies Used

* Python
* PyTorch
* Torchvision
* Pillow
* CustomTkinter
* Tkinter
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn

## Project Structure

```text
FlowerGuard-AI/
├── training/
│   └── model_training.py
├── UI/
│   └── desktop_app.py
├── README.md
├── requirements.txt
└── .gitignore
```

Local-only folders are excluded from GitHub:

```text
dataset/
UI/model/
visualization/
```

These folders may exist on the local machine, but they should not be tracked or pushed to GitHub.

## Dataset Information

The project uses a local flower image dataset for training and testing the classification model.

The dataset contains flower images organized into real and fake/AI-generated classes. It is required for training the model, but it is not included in this repository because it contains many image files and is too large for normal GitHub tracking.

Expected local dataset paths:

```text
dataset/
dataset/training_set/
dataset/test_set/
dataset/training_set.zip
```

Before running the training script, the dataset must be placed locally in the expected folder structure. The exact class folders and image organization must match the paths expected inside `training/model_training.py`.

The dataset should remain local or be shared separately through an external storage platform such as Google Drive, Kaggle, Hugging Face Datasets, or another dataset hosting service.

## Model Information

The desktop application requires a trained model file before it can make predictions.

The trained model weights are not included in this GitHub repository because they are generated artifacts and should not be tracked in normal Git.

Expected local model path:

```text
UI/model/FinalModel/final_model_weights.pth
```

Before running the desktop application, the trained model file must exist locally in the expected path. If the model file is missing, the GUI may open but prediction will not work correctly.

Local model-related files may include:

```text
UI/model/
UI/model/FinalModel/
UI/model/FinalModel/final_model_weights.pth
UI/model/FinalModel/class_names.json
UI/model/FinalModel/accuracy_plot.png
UI/model/FinalModel/confusion_matrix.png
```

These files should remain local and should not be committed to GitHub.

## Why Dataset and Model Files Are Excluded

Large datasets and trained model files are intentionally excluded from this repository for several reasons:

* GitHub repositories should stay lightweight and easy to clone.
* Image datasets can contain thousands of files and may be too large for normal Git tracking.
* Model weight files are generated artifacts.
* Visualization and report outputs can be reproduced locally.
* Excluding large files prevents upload failures and repository bloat.

If the dataset or trained model needs to be shared publicly, it should be uploaded separately and linked in this README later.

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd FlowerGuard-AI
```

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

For GPU-based training, install the PyTorch version that matches your CUDA configuration.

## Usage

### Train the Model

Before training, place the dataset files in the expected local `dataset/` structure.

Run the training script:

```bash
python training/model_training.py
```

Training will not work unless the dataset exists locally in the expected folder structure.

### Run the Desktop Application

Before running the desktop application, make sure the trained model file exists locally in the expected model path:

```text
UI/model/FinalModel/final_model_weights.pth
```

Run the desktop application:

```bash
python UI/desktop_app.py
```

The application loads the trained model locally and classifies the selected flower image as real or fake/AI-generated.

## Local-Only Files

The following files and folders should remain local and should not be committed to GitHub:

```text
dataset/
dataset/training_set.zip
UI/model/
UI/model/FinalModel/
UI/model/FinalModel/final_model_weights.pth
visualization/
README_GITHUB_DRAFT.md
```

These files are excluded because they contain datasets, trained model weights, generated plots, generated reports, draft documentation, or other local artifacts.

## GitHub Upload Notes

This repository should only track source code, documentation, dependency files, and Git configuration.

Recommended files to push:

```text
README.md
.gitignore
requirements.txt
training/model_training.py
UI/desktop_app.py
```

Do not stage or push:

```text
dataset/
UI/model/
visualization/
*.zip
*.pth
*.pt
*.h5
*.keras
README_GITHUB_DRAFT.md
```

## Limitations

* Training requires the dataset to be available locally.
* Prediction requires a trained model file.
* The model result depends on dataset quality, class balance, preprocessing, model configuration, and training settings.
* The system is a prototype and should not be used as the only decision mechanism in a commercial platform.
* Verified performance metrics should be added only after reproducible evaluation results are available.

## Future Improvements

* Add desktop application screenshots
* Add sample test images for demonstration
* Add external dataset or model download links
* Add verified model evaluation metrics
* Improve the GUI layout and user feedback messages
* Add stronger error handling for missing dataset or model files
* Extend the system to other e-commerce product image categories

## Author

Mazcuud Ali

GitHub: @mazcuudali9
