import pandas as pd
import numpy as np
import lightgbm as lgb
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def load_data():
    receivals = pd.read_csv('receivals.csv', low_memory=False)
    purchase_orders = pd.read_csv('purchase_orders.csv', low_memory=False)
    prediction_mapping = pd.read_csv('prediction_mapping.csv')
    sample_submission = pd.read_csv('sample_submission.csv')
    
    receivals['date_arrival'] = pd.to_datetime(receivals['date_arrival'], utc=True)
    purchase_orders['delivery_date'] = pd.to_datetime(purchase_orders['delivery_date'], utc=True)
    receivals['net_weight'] = receivals['net_weight'].fillna(0)
    
    print(f"✓ Data loaded")
    return receivals, purchase_orders, prediction_mapping, sample_submission


def get_baseline(receivals, rm_id, as_of_date, forecast_days):
    """
    Simplified baseline - just 90-day average
    """
    hist = receivals[
        (receivals['rm_id'] == rm_id) &
        (receivals['date_arrival'] >= as_of_date - timedelta(days=90)) &
        (receivals['date_arrival'] < as_of_date)
    ]
    
    if len(hist) == 0:
        return 0
    
    daily_rate = hist['net_weight'].sum() / 90
    baseline = daily_rate * forecast_days * 0.82  # Conservative
    
    return baseline


def create_minimal_features(receivals, purchase_orders, rm_id, as_of_date, forecast_days):
    """
    Minimal but effective feature set
    """
    hist = receivals[
        (receivals['rm_id'] == rm_id) &
        (receivals['date_arrival'] < as_of_date)
    ]
    
    if len(hist) == 0:
        return None
    
    features = {'forecast_days': forecast_days}
    
    # Only 2 key windows
    for window in [30, 90]:
        window_data = hist[hist['date_arrival'] >= as_of_date - timedelta(days=window)]
        
        if len(window_data) > 0:
            features[f'sum_{window}'] = window_data['net_weight'].sum()
            features[f'mean_{window}'] = window_data['net_weight'].mean()
            features[f'std_{window}'] = window_data['net_weight'].std() if len(window_data) > 1 else 0
            features[f'count_{window}'] = len(window_data)
        else:
            features[f'sum_{window}'] = 0
            features[f'mean_{window}'] = 0
            features[f'std_{window}'] = 0
            features[f'count_{window}'] = 0
    
    # Essential derived features
    features['trend'] = features['sum_30'] / max(features['sum_90'], 1)
    features['cv'] = features['std_90'] / features['mean_90'] if features['mean_90'] > 0 else 0
    features['days_since'] = (as_of_date.date() - hist['date_arrival'].max().date()).days
    
    # PO features
    rm_products = hist['product_id'].unique()
    forecast_end = as_of_date + timedelta(days=forecast_days)
    
    future_pos = purchase_orders[
        (purchase_orders['product_id'].isin(rm_products)) &
        (purchase_orders['delivery_date'] >= as_of_date) &
        (purchase_orders['delivery_date'] < forecast_end)
    ]
    
    features['po_qty'] = future_pos['quantity'].sum() if len(future_pos) > 0 else 0
    
    # Month
    features['month'] = as_of_date.month
    
    return features


def create_minimal_training(receivals, purchase_orders):
    """
    Minimal training set for speed
    """
    print("\nCreating minimal training data...")
    
    samples = []
    all_rms = receivals['rm_id'].dropna().unique()
    
    # ULTRA-FAST: Only 12 cutoff dates
    cutoffs = []
    for year in [2024]:  # Only 1 year
        for month in [1, 3, 5, 7, 9, 11]:  # Every 2 months
            cutoffs.append(pd.Timestamp(f'{year}-{month:02d}-01', tz='UTC'))
            cutoffs.append(pd.Timestamp(f'{year}-{month:02d}-15', tz='UTC'))
    
    cutoffs = sorted(set([c for c in cutoffs if c < receivals['date_arrival'].max() - timedelta(days=150)]))
    
    # ULTRA-FAST: Only 3 horizons
    horizons = [30, 90, 150]
    
    print(f"Processing {len(all_rms)} materials × {len(cutoffs)} cutoffs × {len(horizons)} horizons...")
    print(f"Total: {len(all_rms) * len(cutoffs) * len(horizons):,} iterations")
    
    for rm_id in all_rms:
        for cutoff in cutoffs:
            for horizon in horizons:
                baseline = get_baseline(receivals, rm_id, cutoff, horizon)
                feat = create_minimal_features(receivals, purchase_orders, rm_id, cutoff, horizon)
                
                if feat is None:
                    continue
                
                actual = receivals[
                    (receivals['rm_id'] == rm_id) &
                    (receivals['date_arrival'] >= cutoff) &
                    (receivals['date_arrival'] < cutoff + timedelta(days=horizon))
                ]
                
                actual_value = actual['net_weight'].sum()
                
                feat['baseline'] = baseline
                feat['actual'] = actual_value
                feat['residual'] = actual_value - baseline
                
                samples.append(feat)
    
    df = pd.DataFrame(samples).dropna()
    print(f"✓ Created {len(df):,} samples")
    
    return df


def train_minimal_model(X_train, y_train, X_val, y_val):
    """
    Fast training with minimal settings
    """
    print("\nTraining minimal model...")
    
    params = {
        'objective': 'quantile',
        'alpha': 0.18,
        'num_leaves': 31,  # Minimal
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.9,
        'bagging_freq': 5,
        'min_data_in_leaf': 50,
        'verbose': -1
    }
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val)
    
    model = lgb.train(
        params, 
        train_data, 
        num_boost_round=400,  # Very few rounds
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]
    )
    
    print(f"✓ Trained in {model.num_trees()} iterations")
    
    return model


def predict_minimal(receivals, purchase_orders, prediction_mapping, model, feature_cols):
    """
    Fast prediction
    """
    print("\nGenerating predictions...")
    
    predictions = []
    
    for idx, row in prediction_mapping.iterrows():
        if idx % 10000 == 0:
            print(f"  {idx:,}/{len(prediction_mapping):,}")
        
        rm_id = row['rm_id']
        end_date = pd.to_datetime(row['forecast_end_date'], utc=True)
        forecast_days = (end_date.date() - pd.Timestamp('2025-01-01').date()).days + 1
        as_of_date = pd.Timestamp('2024-12-31', tz='UTC')
        
        baseline = get_baseline(receivals, rm_id, as_of_date, forecast_days)
        feat = create_minimal_features(receivals, purchase_orders, rm_id, as_of_date, forecast_days)
        
        if feat is None or baseline == 0:
            predictions.append(baseline)
            continue
        
        feat['baseline'] = baseline
        
        X = pd.DataFrame([feat])[feature_cols]
        predicted_residual = model.predict(X)[0]
        
        final_pred = (baseline + predicted_residual) * 0.93
        
        predictions.append(max(0, final_pred))
    
    return predictions


def main():
    import time
    start_time = time.time()
    
    print("="*70)
    print("ULTRA-FAST FORECAST ")
    print("="*70)
    
    receivals, po, pred_map, sample_sub = load_data()
    
    train_df = create_minimal_training(receivals, po)
    
    feature_cols = [c for c in train_df.columns 
                   if c not in ['baseline', 'actual', 'residual']]
    
    split = int(len(train_df) * 0.85)
    X_train = train_df[feature_cols].iloc[:split]
    y_train = train_df['residual'].iloc[:split]
    X_val = train_df[feature_cols].iloc[split:]
    y_val = train_df['residual'].iloc[split:]
    val_baseline = train_df['baseline'].iloc[split:].values
    val_actual = train_df['actual'].iloc[split:].values
    
    print(f"\nTrain: {len(X_train):,}, Val: {len(X_val):,}, Features: {len(feature_cols)}")
    
    model = train_minimal_model(X_train, y_train, X_val, y_val)
    
    val_pred_residual = model.predict(X_val)
    val_predictions = val_baseline + val_pred_residual
    val_loss = np.mean(np.maximum(0.2 * (val_actual - val_predictions),
                                   0.8 * (val_predictions - val_actual)))
    
    print(f"\n✓ Validation P20 Loss: {val_loss:.2f}")
    
    preds = predict_minimal(receivals, po, pred_map, model, feature_cols)
    
    sub = sample_sub.copy()
    sub['predicted_weight'] = preds
    sub.to_csv('submission_ultrafast.csv', index=False)
    
    elapsed = time.time() - start_time
    
    print("\n" + "="*70)
    print("submission_ultrafast.csv")
    print(f"   Mean: {np.mean(preds):.1f} kg")
    print(f"   Runtime: {elapsed/60:.1f} minutes")
    print("="*70)
    print("\n TRADE-OFFS:")
    print("="*70)
    
    return model, sub


if __name__ == "__main__":
    model, sub = main()
