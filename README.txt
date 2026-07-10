# Spacecraft Telemetry Anomaly Detection: Data Preparation Pipeline

This repository contains the data preparation, feature engineering, and automated FDIR (Fault Detection, Isolation, and Recovery) routing pipelines developed for spacecraft telemetry anomaly detection. 

The codebase processes raw 1D telemetry time series from both ESA and NASA missions, slicing them via sliding windows. It employs a dual-output strategy:
1. 1D Tensors (.npy): Extracts normalized sequential data to directly train generative models (e.g., TimeGAN, TimeVAE, VAE).
2. 2D Images (.png): Converts the windows into Adaptive Recurrence Plots (A-RP) suitable for downstream deep learning models (e.g., CNNs) and visual validation.

-------------------------------------------------------------------------------
IMPORTANT NOTE REGARDING DATASETS
The raw telemetry datasets, the metadata .csv files, and the generated datasets 
(.npy and .png output folders) are NOT included in this repository due to 
GitHub's file size limitations. 

To run these scripts, you must acquire the official datasets (both telemetry 
data and metadata logs) and place them in the correct directory structure 
(explained below) before execution.
-------------------------------------------------------------------------------

# Repository Contents
* ESA.m : MATLAB pipeline for processing the ESA Anomaly Detection Benchmark. Handles local normalization, A-RP generation via Piecewise Aggregate Approximation (PAA), and temporal intersection routing based on mission logs. Dual-exports 1D .npy tensors and 2D A-RP images.
* SMAP_MSL_Pipeline.m : MATLAB pipeline for processing NASA's SMAP and MSL datasets. Implements global normalization to preserve amplitude shifts and a mathematical heuristic engine to automatically extract physical fault taxonomies (Bias, Drift, Stuck, Erratic, Spikes). Dual-exports .npy and .png.
* VAE_ProofOfConcept.py : A standalone Python/PyTorch script that acts as a Generative AI Proof of Concept. It defines an Encoder-Decoder Variational Autoencoder (VAE) to train on 1D sequences and synthesize novel telemetry waves.
* convert_all.py : A Python utility script to extract and convert raw telemetry archives into standard .csv files for the ESA pipeline.
* npy-matlab/ : A library required by MATLAB to correctly write and serialize the .npy tensor arrays. (Must be included in the repo).

# Directory Setup & Prerequisites

Before running the code, ensure you have MATLAB (with the Statistics and Machine Learning Toolbox) and Python 3 installed. You will need to recreate the following folder structures on your local machine and populate them with the raw data.

1. ESA-ADB Dataset Setup
Create a folder named `ESA-Mission1/` in the root directory. Move the ESA-specific metadata CSV files (labels.csv, anomaly_types.csv, channels.csv, telecommands.csv) inside it, and create a `channels/` subdirectory containing the raw telemetry files.

Capone_Thesis/
|-- ESA.m
|-- convert_all.py
|-- npy-matlab/
|-- ESA-Mission1/
|   |-- labels.csv
|   |-- anomaly_types.csv
|   |-- channels/
|       |-- channel_1.zip 
|       |-- channel_2.zip

*Note: Run `python convert_all.py` first to automatically extract the .zip archives and prepare the .csv telemetry files.*


2. NASA SMAP/MSL Dataset Setup
Create a folder named `data/test/` in the root directory and place the raw .npy telemetry arrays inside it. The labeled_anomalies.csv metadata file should remain in the root directory.

Capone_Thesis/
|-- SMAP_MSL_Pipeline.m
|-- labeled_anomalies.csv
|-- npy-matlab/
|-- data/
|   |-- test/
|       |-- A-1.npy
|       |-- P-1.npy


# Usage
1. Prepare ESA Data: Run `python convert_all.py` in your terminal to prepare the ESA telemetry files.
2. Run NASA Pipeline: Open `SMAP_MSL_Pipeline.m` in MATLAB and run it. The script will generate a new directory named Dataset_SMAP_MSL/ containing the organized A-RP images, .npy tensors, exploratory plots, and a consolidated metadata.csv.
3. Run ESA Pipeline: Open `ESA.m` in MATLAB and run it. The script will generate a new directory named Dataset_AI/ with the corresponding images, tensors, and analysis plots.
4. Test Generative AI: Run `python VAE_ProofOfConcept.py` to train a PyTorch Variational Autoencoder on 1D sequences and synthesize novel telemetry patterns.

*Note: Both MATLAB scripts are configured to automatically wipe clean their respective output directories upon execution to ensure a clean dataset state.*
