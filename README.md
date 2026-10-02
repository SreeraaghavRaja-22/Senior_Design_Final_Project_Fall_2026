# Senior_Design_Final_Project_Fall_2026

## Current File Directory

Senior-Design-Final-Project-Fall-2026
|
|-.vscode
|-Data_Training
|-FP_Board1
|-FP_Board2
|
|-README

## Possible Directory for Data_Training

data-training/
├── venv/
├── data/
│   ├── raw/            # CSVs from the ESP32 logger
│   └── processed/      # windowed, filtered arrays
├── notebooks/
│   ├── 01_pipeline_test.ipynb     # the synthetic-data script
│   └── 02_real_data.ipynb         # once you have recordings
├── preprocess.py       # filtering and windowing, shared by training and your C check
├── models/
│   ├── liveness.tflite
│   └── liveness_model.h
└── firmware/           # ESP-IDF project(s)
