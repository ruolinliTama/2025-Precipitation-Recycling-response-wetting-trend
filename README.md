# Code for: Self-limiting precipitation recycling during event-scale wet episodes in north-western China

**Authors:** Ruolin Li, Yang Cui, Qi Feng  
**Correspondence:** cuiyang@cma.gov.cn; qifeng@lzb.ac.cn  
**Submitted to:** Hydrology and Earth System Sciences (HESS)  

## Overview
This repository contains the source code used to process data, calculate moisture recycling rates, and perform machine learning analysis for the paper "Self-limiting precipitation recycling during event-scale wet episodes in north-western China’s semi-arid transition zone".

## Repository Structure

1. **01_Event_Detection.ipynb**: 
   - Processes daily station precipitation data.
   - Identifies regional wet events using a dual-threshold method (Section 2.5 of the paper).

2. **02_Recycling_Rate_Calc.ipynb**: 
   - Implements the hourly two-reservoir moisture tracking model (Section 2.3).
   - Calculates the Precipitation Recycling Rate (RR) using ERA5 data.

3. **03_Model_and_Elasticity.ipynb**: 
   - Preprocesses data for machine learning.
   - Trains surrogate models (CatBoost, XGBoost) to emulate RR.
   - Performs K-Means clustering to identify feedback regimes.
   - Conducts counterfactual perturbation experiments to calculate Elasticity ($\eta_{\%}$).

## Data Availability
- **ERA5 Data:** Publicly available from the Copernicus Climate Change Service (https://cds.climate.copernicus.eu/).
- **Station Data:** Available from the authors upon reasonable request due to institutional policies.

## Usage
To run the notebooks, install the dependencies listed in `requirements.txt`:
```bash
pip install -r requirements.txt

License
This project is licensed under the MIT License - see the LICENSE file for details.

Citation
If you use this code, please cite our paper:

Li, R., Cui, Y., & Feng, Q. (2025). Self-limiting precipitation recycling during event-scale wet episodes in north-western China’s semi-arid transition zone. Hydrology and Earth System Sciences.