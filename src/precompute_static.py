#!/usr/bin/env python3
"""
precompute_static.py - Pre-compute and cache static geographic features per node

Caches:
- Power plant distances/capacity (node ↔ 1,570 plants)
- Coast distance
- Nearest weather station mapping
- Node metadata (area, type, normalized coords)

This eliminates redundant haversine calculations during feature engineering.
"""

import os
import sys
import json
import pickle
import logging
from typing import Dict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from geo_utils import haversine_distance, distance_to_coast, find_nearest_points, points_within_radius
from caiso_nodes import get_california_nodes

LOG_DIR = '/app/data/training' if os.path.exists('/app') else os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'training')
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, 'precompute.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# California bounds
LAT_MIN, LAT_MAX = 32.5, 42.0
LON_MIN, LON_MAX = -124.5, -114.0


def precompute_node_features(plants_df: pd.DataFrame = None,
                             stations_path: str = None,
                             output_path: str = None) -> Dict[str, Dict]:
    """
    Pre-compute all static features for every California node.

    Returns:
        Dict[node_id] -> {feature_name: value, ...}
    """
    ca_nodes = get_california_nodes()
    logger.info(f"Computing static features for {len(ca_nodes)} nodes...")

    # Load plants
    if plants_df is None:
        plants_path = '/app/data/downloads/power_plants.pkl' if os.path.exists('/app') else \
            os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'downloads', 'power_plants.pkl')
        if os.path.exists(plants_path):
            plants_df = pd.read_pickle(plants_path)
            logger.info(f"Loaded {len(plants_df)} power plants")
        else:
            plants_df = pd.DataFrame()
            logger.warning("No power plants file found, grid features will be defaults")

    # Load stations
    if stations_path is None:
        stations_path = os.path.join(os.path.dirname(__file__), 'stations.json')
    stations = []
    if os.path.exists(stations_path):
        with open(stations_path, 'r') as f:
            stations = json.load(f)
        logger.info(f"Loaded {len(stations)} weather stations")

    cache = {}
    total = len(ca_nodes)

    for i, (node_id, info) in enumerate(ca_nodes.items()):
        if (i + 1) % 200 == 0:
            logger.info(f"  {i+1}/{total} nodes processed")

        lat = info['latitude']
        lon = info['longitude']
        area = info.get('area', 'CA')
        node_type = info.get('node_type', 'LOAD')

        features = {}

        # Geo
        features['latitude'] = lat
        features['longitude'] = lon
        features['latitude_normalized'] = (lat - LAT_MIN) / (LAT_MAX - LAT_MIN)
        features['longitude_normalized'] = (lon - LON_MIN) / (LON_MAX - LON_MIN)
        features['distance_to_coast_km'] = distance_to_coast(lat, lon)

        # Node type
        features['is_load_node'] = 1.0 if node_type == 'LOAD' else 0.0
        features['is_gen_node'] = 1.0 if node_type == 'GEN' else 0.0

        # Area one-hot
        top_areas = ['CA', 'NV', 'BANC', 'LADWP', 'TIDC']
        for a in top_areas:
            features[f'area_{a}'] = 1.0 if area == a else 0.0
        features['area_OTHER'] = 1.0 if area not in top_areas else 0.0

        # Grid features (power plants)
        if len(plants_df) > 0:
            nearest = find_nearest_points(lat, lon, plants_df, n=1)
            if len(nearest) > 0:
                features['distance_to_nearest_plant_km'] = float(nearest.iloc[0]['distance_km'])
                features['nearest_plant_capacity_mw'] = float(nearest.iloc[0].get('capacity_mw', 0))
            else:
                features['distance_to_nearest_plant_km'] = 100.0
                features['nearest_plant_capacity_mw'] = 0.0

            nearby = points_within_radius(lat, lon, plants_df, 50.0)
            features['plants_within_50km'] = len(nearby)
            features['total_capacity_within_50km'] = float(nearby['capacity_mw'].sum()) if len(nearby) > 0 else 0.0
        else:
            features['distance_to_nearest_plant_km'] = 100.0
            features['nearest_plant_capacity_mw'] = 0.0
            features['plants_within_50km'] = 0
            features['total_capacity_within_50km'] = 0.0

        # Nearest weather stations (top 5 IDs + distances for fast interpolation)
        if stations:
            dists = []
            for s in stations:
                d = haversine_distance(lat, lon, s['latitude'], s['longitude'])
                dists.append((s.get('id', ''), d))
            dists.sort(key=lambda x: x[1])
            features['nearest_stations'] = [sid for sid, _ in dists[:5]]
            features['nearest_station_dists'] = [round(d, 2) for _, d in dists[:5]]

        cache[node_id] = features

    logger.info(f"✅ Computed static features for {len(cache)} nodes")

    # Save
    if output_path is None:
        output_path = '/app/data/downloads/node_static_features.pkl' if os.path.exists('/app') else \
            os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'downloads', 'node_static_features.pkl')

    with open(output_path, 'wb') as f:
        pickle.dump(cache, f)
    logger.info(f"✅ Saved to {output_path}")

    return cache


if __name__ == '__main__':
    logger.info("=" * 70)
    logger.info("PRE-COMPUTING STATIC NODE FEATURES")
    logger.info("=" * 70)
    precompute_node_features()
    logger.info("DONE ✅")
