# 03_Model_and_Elasticity.ipynb
# Description: Machine learning surrogate modeling, clustering, and counterfactual elasticity (eta) analysis.
# Associated Sections: 2.6, 2.7, 2.8 of Li et al. (HESS, 2025)

import pandas as pd
import numpy as np
import shap
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

# ==========================================
# 1. Data Preparation
# ==========================================
def load_and_preprocess(event_data_path):
    """
    Load event-based data frame with predictors (TCWV, Wind, P, E, etc.) and target (RR).
    Perform Logit Transform on RR.
    """
    df = pd.read_csv(event_data_path)
    
    # Logit Transform (Eq. 1)
    # Clip RR to avoid inf
    df['RR'] = df['RR'].clip(1e-4, 1-1e-4)
    df['y_logit'] = np.log(df['RR'] / (1 - df['RR']))
    
    return df

# ==========================================
# 2. Surrogate Modeling (Section 2.6)
# ==========================================
def train_surrogate_models(X, y, events):
    """
    Train ensemble models using Leave-One-Event-Out (LOEO) validation.
    """
    models = {}
    # Example using CatBoost
    model = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.1, verbose=0)
    
    # Fit on full dataset for demonstration (In paper: Cross-Validation used)
    model.fit(X, y)
    models['catboost'] = model
    
    return models

# ==========================================
# 3. Clustering (Section 2.7)
# ==========================================
def classify_regimes(df_events):
    """
    K-Means clustering on event-mean properties to identify regimes:
    Cluster 0: Advection-dominated
    Cluster 1: Wetter-Local
    Cluster 2: Warm-Dry
    """
    features = ['eta_mean', 'P_mean', 'E_mean', 'TCWV_mean', 'T2M_mean']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_events[features])
    
    kmeans = KMeans(n_clusters=3, random_state=42)
    df_events['cluster'] = kmeans.fit_predict(X_scaled)
    
    return df_events['cluster']

# ==========================================
# 4. Counterfactual Elasticity (Section 2.8)
# ==========================================
def calculate_elasticity(model, base_data, perturbation_scale=1.10):
    """
    Compute Percentage Elasticity (eta%) via counterfactual perturbation.
    Eq. 12: eta% = 100 * [(ln(RR'*P') - ln(RR*P)) / (ln P' - ln P) - 1]
    """
    # 1. Base Prediction
    y_pred_base = model.predict(base_data)
    RR_base = 1 / (1 + np.exp(-y_pred_base)) # Inverse Logit
    P_base = base_data['tp']
    
    # 2. Perturbed Prediction (Counterfactual)
    perturbed_data = base_data.copy()
    # Scale precipitation and related moisture variables
    perturbed_data['tp'] *= perturbation_scale
    
    y_pred_pert = model.predict(perturbed_data)
    RR_pert = 1 / (1 + np.exp(-y_pred_pert))
    P_pert = P_base * perturbation_scale
    
    # 3. Compute Eta
    # Numerator: ln(Recycled_Pert) - ln(Recycled_Base)
    delta_ln_R = np.log(RR_pert * P_pert) - np.log(RR_base * P_base)
    # Denominator: ln(P_Pert) - ln(P_Base)
    delta_ln_P = np.log(P_pert) - np.log(P_base)
    
    eta = (delta_ln_R / delta_ln_P)
    eta_percent = 100 * (eta - 1)
    
    return eta_percent

# ==========================================
# 5. Execution Example
# ==========================================
# if __name__ == "__main__":
#     df = load_and_preprocess("data/event_hourly_data.csv")
#     X = df.drop(columns=['RR', 'y_logit', 'event_id'])
#     y = df['y_logit']
    
#     # Train
#     models = train_surrogate_models(X, y, df['event_id'])
    
#     # Calculate Elasticity for a +10% wetting scenario
#     eta_10pct = calculate_elasticity(models['catboost'], X, perturbation_scale=1.10)
#     print(f"Mean Elasticity: {eta_10pct.mean():.2f}%")