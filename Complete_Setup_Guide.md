# 🌿 Plant Doctor AI, Complete Setup Guide

This guide explains how to download, train, set up, and run Plant Doctor AI.

There are two main parts:

1. **Model Training:** Train the AI models using Google Colab.
2. **GUI Application:** Run the completed application locally using Gradio.

---

## Part 1: Download the Project

1. Open the GitHub repository.
2. Click the green **Code** button.
3. Select **Download ZIP**.
4. Extract the downloaded folder.
5. Open the project folder.

## Part 2: Train the Models in Google Colab

### Step 1: Open Google Colab

Visit https://colab.research.google.com/

Sign in using your Google account.

### Step 2: Upload the Notebook

1. Select File.
2. Click Upload notebook.
3. Upload `Plant_Doctor_Complete_Project_Code.ipynb`.

### Step 3: Enable GPU

1. Open Runtime.
2. Select Change runtime type.
3. Choose T4 GPU (if available).
4. Save.

### Step 4: Run the Notebook

1. Run the notebook cells in their existing order.
2. Allow Google Drive access when requested.
3. Wait for the datasets to download and prepare.
4. Let the training and evaluation steps finish.

**Important:** The notebook already contains the training and dataset preparation code. You do not need to write additional training code.

### Step 5: Download Trained Models

After successful training, open your Google Drive and locate:

`MyDrive/PlantDoctor/`

Download these files:

```text
mobilenetv2_finetuned_best.keras
disease_segmentation_unet.keras
leaf_segmentation_best.pt
class_names.json
```

These files are needed by the GUI.

---

## Part 3: Prepare the GUI Application

Place the four downloaded files in the same directory as `Plant_Doctor_GUI_Code.py`.

Your folder should look like this:

```text
plant-doctor-ai/
│
├── Sample_Test_Images/
│
├── Plant_Doctor_GUI_Code.py
├── Plant_Doctor_Complete_Project_Code.ipynb
│
├── mobilenetv2_finetuned_best.keras
├── disease_segmentation_unet.keras
├── leaf_segmentation_best.pt
├── class_names.json
│
└── README.md
```

---

## Part 4: Install Python and Dependencies

### Step 1: Install Python

Download Python from:

https://www.python.org/downloads/

Install a Python version compatible with TensorFlow and the other project libraries.

### Step 2: Open PowerShell

Open PowerShell inside the project folder.

### Step 3: Create a Virtual Environment

```powershell
python -m venv .venv
```

### Step 4: Activate the Environment

For Windows PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install Libraries

```powershell
python -m pip install --upgrade pip
python -m pip install gradio tensorflow ultralytics numpy pillow reportlab
```

Wait until the installation completes.

---

## Part 5: Run Plant Doctor AI

Run this command:

```powershell
python Plant_Doctor_GUI_Code.py
```

Wait for Gradio to start.

Open the following address in your browser:

http://127.0.0.1:7860

Keep PowerShell open while using the application.

---

## Part 6: Test a Leaf Image

1. Open the **Check a Leaf** tab.
2. Upload an image from `Sample_Test_Images`.
3. Click **Check My Leaf**.
4. View the top 5 possible disease predictions.
5. Check the U-Net affected-area mask and red overlay.
6. View the YOLO leaf detection result.
7. Click **Make PDF Report** to generate your report.

---

## Troubleshooting

### Problem: PowerShell does not allow script activation

Run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the virtual environment again.

### Problem: Module not found

Install the required libraries again:

```powershell
python -m pip install gradio tensorflow ultralytics numpy pillow reportlab
```

### Problem: Model file not found

Check that all four trained model files are in the same folder as `Plant_Doctor_GUI_Code.py`.

### Problem: Port 7860 is already in use

Close the previous Gradio application or stop its running PowerShell process before starting another instance.

### Problem: Installation takes too long

Check your internet connection and retry with:

```powershell
python -m pip install --default-timeout=100 --retries=10 gradio tensorflow ultralytics numpy pillow reportlab
```

---

## Important Notes

- Model training is performed in Google Colab.
- The trained models are downloaded from Google Drive.
- The GUI runs locally using Python and Gradio.
- The application needs all four trained model and class files.
- Predictions are AI-generated suggestions, not guaranteed agricultural diagnoses.
- Do not close the terminal while the application is running.

**Plant Doctor AI, From model training to leaf analysis.**