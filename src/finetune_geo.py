#!/usr/bin/env python3
"""
finetune_geo.py - Transfer Learning for Geo Price Model

Freezes lower layers of the trained model and fine-tunes upper layers
with new data. This allows the model to adapt to recent market patterns
without full retraining.

Frozen:  Dense(128) + Dense(64)  — general spatial/temporal representations
Tuned:   Dense(32, tanh) + Dense(1) — price output adaptation
"""

import os
import sys
import json
import pickle
import logging
from datetime import datetime
from typing import Dict, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from sklearn.model_selection import train_test_split

from train_geo import GeoPricePredictor, GeoModelConfig, symlog, inv_symlog

LOG_DIR = '/app/data/training' if os.path.exists('/app') else os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'training')
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, 'finetune_geo.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# Fine-tune config
FINETUNE_LR = 0.0001          # Lower LR for fine-tuning
FINETUNE_EPOCHS = 30
FINETUNE_BATCH_SIZE = 64
FREEZE_LAYERS = ['dense_0', 'dense_1']  # Freeze first two dense layers


def finetune_model(new_data_path: str,
                   model_dir: str = None,
                   epochs: int = FINETUNE_EPOCHS,
                   lr: float = FINETUNE_LR) -> Tuple[GeoPricePredictor, Dict]:
    """
    Fine-tune existing model with new data.

    Args:
        new_data_path: Path to new training data (geo_training.pkl format)
        model_dir: Directory containing existing model
        epochs: Fine-tune epochs
        lr: Learning rate (should be lower than initial training)

    Returns:
        (updated predictor, metrics dict)
    """
    if model_dir is None:
        model_dir = '/app/data/models' if os.path.exists('/app') else \
            os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'models')

    logger.info("=" * 70)
    logger.info("FINE-TUNING GEO MODEL (Transfer Learning)")
    logger.info("=" * 70)

    # Load existing model
    model_path = os.path.join(model_dir, 'geo_model.keras')
    scaler_path = os.path.join(model_dir, 'geo_scaler.pkl')
    features_path = os.path.join(model_dir, 'geo_features.json')

    if not all(os.path.exists(p) for p in [model_path, scaler_path, features_path]):
        logger.error("Base model not found. Run full training first.")
        return None, {}

    predictor = GeoPricePredictor.load(model_path, scaler_path, features_path)
    logger.info(f"Loaded base model with {len(predictor.feature_names)} features")

    # Freeze lower layers
    frozen_count = 0
    for layer in predictor.model.layers:
        if layer.name in FREEZE_LAYERS or layer.name.startswith('batch_normalization'):
            # Freeze dense_0, dense_1, and their batch norm layers
            if any(layer.name.startswith(prefix) for prefix in ['dense_0', 'dense_1', 'batch_normalization_0', 'batch_normalization_1']):
                layer.trainable = False
                frozen_count += 1

    # Also freeze by index: first 6 layers (dense_0 + bn + dropout + dense_1 + bn + dropout)
    for layer in predictor.model.layers[:6]:
        layer.trainable = False
        frozen_count += 1

    logger.info(f"Frozen {frozen_count} layers (lower representations)")
    logger.info(f"Trainable layers: {[l.name for l in predictor.model.layers if l.trainable]}")

    # Recompile with lower LR and HuberLoss
    predictor.model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.Huber(delta=1.0),
        metrics=['mae']
    )

    # Load new data
    logger.info(f"Loading new data: {new_data_path}")
    new_df = pd.read_pickle(new_data_path)
    logger.info(f"New data: {len(new_df)} records")

    # Prepare features
    exclude_cols = ['price', 'node', 'energy', 'congestion', 'loss', 'timestamp']
    feature_cols = [c for c in predictor.feature_names if c in new_df.columns]

    if len(feature_cols) < len(predictor.feature_names):
        missing = set(predictor.feature_names) - set(feature_cols)
        logger.warning(f"Missing {len(missing)} features in new data, filling with 0: {list(missing)[:5]}...")
        for col in missing:
            new_df[col] = 0.0
        feature_cols = predictor.feature_names

    X = new_df[feature_cols].values
    y = new_df['price'].values

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    logger.info(f"Price range: ${y.min():.2f} - ${y.max():.2f}")
    logger.info(f"Symlog range: {symlog(y).min():.3f} - {symlog(y).max():.3f}")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )

    # Scale features using existing scaler (don't refit!)
    X_train_scaled = predictor.scaler.transform(X_train)
    X_test_scaled = predictor.scaler.transform(X_test)

    # Symlog transform targets
    y_train_sym = symlog(y_train)
    y_test_sym = symlog(y_test)

    # Fine-tune
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1
        )
    ]

    logger.info(f"Fine-tuning for {epochs} epochs (LR={lr})...")
    history = predictor.model.fit(
        X_train_scaled, y_train_sym,
        epochs=epochs,
        batch_size=FINETUNE_BATCH_SIZE,
        validation_data=(X_test_scaled, y_test_sym),
        callbacks=callbacks,
        verbose=2
    )

    # Evaluate (in original scale)
    metrics = predictor.evaluate(X_test, y_test)

    logger.info("=" * 70)
    logger.info("FINE-TUNE RESULTS")
    logger.info("=" * 70)
    logger.info(f"Test MAE:  ${metrics['mae']:.2f}/MWh")
    logger.info(f"Test RMSE: ${metrics['rmse']:.2f}/MWh")
    logger.info(f"Test R²:   {metrics['r2']:.4f}")

    # Save updated model (overwrite)
    predictor.save(model_path, scaler_path, features_path)

    # Update metadata
    metadata_path = os.path.join(model_dir, 'geo_metadata.json')
    metadata = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

    metadata['last_finetune'] = {
        'timestamp': datetime.now().isoformat(),
        'new_samples': len(new_df),
        'epochs_run': len(history.history['loss']),
        'metrics': metrics,
        'learning_rate': lr,
        'frozen_layers': FREEZE_LAYERS
    }

    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    logger.info("✅ Fine-tuned model saved")
    return predictor, metrics


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Fine-tune geo model with new data')
    parser.add_argument('--data', type=str, required=True, help='Path to new training data')
    parser.add_argument('--model-dir', type=str, default=None, help='Model directory')
    parser.add_argument('--epochs', type=int, default=FINETUNE_EPOCHS)
    parser.add_argument('--lr', type=float, default=FINETUNE_LR)

    args = parser.parse_args()
    finetune_model(args.data, args.model_dir, args.epochs, args.lr)
