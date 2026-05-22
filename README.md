# Biomass Supercapacitor Predictor

##  Overview
This project uses Machine Learning models to predict how well biomass-based supercapacitor materials work. It was built using data from research papers. Focuses on estimating how much energy these materials can store.

## Objective
The goal is to create a model that helps researchers guess how well supercapacitors will work without having to do lots of experiments in the lab.

# Dataset
Here are some details about the data used:

- It came from research papers about supercapacitors made from biomass.

- There are over 900 data points.

- The data includes information about the materials how they were made and how well they work.

##  Machine Learning Models Used

The following models were used:

- CatBoost Regressor

- XGBoost Regressor

- Random Forest Regressor

## Evaluation Metrics

The performance of the models was measured using:

- R² Score

- Mean Squared Error (MSE)

- Root Mean Squared Error (RMSE)

## Tech Stack

The project used:

- Python

- Pandas and NumPy for data work

- Scikit-learn for Machine Learning

- CatBoost and XGBoost for some models

- Matplotlib and Seaborn for plotting

##  How to Run

```bash

# Clone the repository

git clone https://github.com/duo311/Biomass-Supercapacitor-Predictor.git

# Move, into directory

cd Biomass-Supercapacitor-Predictor

# Install dependencies

pip install -r requirements.txt

# Run notebook or script

```

project structure
├── data/
├── notebooks/
├── models/
├── ML Code.ipynb
├── README.md
