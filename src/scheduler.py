#!/usr/bin/env python3
"""
scheduler.py - Periodic Data Collection & Fine-Tuning Service

Runs as a separate Docker service that:
1. Downloads new CAISO price data (daily/weekly)
2. Builds features from new data
3. Fine-tunes the model (frozen lower layers)
4. Logs results

Schedule:
- Daily 3:00 AM: Download latest prices (last 24h)
- Weekly Sunday 4:00 AM: Fine-tune model with accumulated new data
"""

import os
import sys
import logging
import time
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

LOG_DIR = '/app/data/training' if os.path.exists('/app') else os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'training')
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - [scheduler] %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, 'scheduler.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Paths
DATA_DIR = '/app/data' if os.path.exists('/app') else os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
DOWNLOADS_DIR = os.path.join(DATA_DIR, 'downloads')
MODELS_DIR = os.path.join(DATA_DIR, 'models')
INCREMENTAL_DIR = os.path.join(DOWNLOADS_DIR, 'incremental')
os.makedirs(INCREMENTAL_DIR, exist_ok=True)


def job_download_daily():
    """Download last 24h of CAISO prices for sampled nodes"""
    logger.info("=" * 50)
    logger.info("JOB: Daily price download")
    logger.info("=" * 50)

    try:
        from download_geo import GeoDataDownloader

        downloader = GeoDataDownloader(INCREMENTAL_DIR)

        # Download last 2 days (overlap for safety)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=2)

        start_str = start_date.strftime('%Y%m%d')
        end_str = end_date.strftime('%Y%m%d')

        # Use a subset of nodes for daily updates (faster)
        nodes = downloader.sample_nodes(30, strategy='stratified')

        logger.info(f"Downloading {len(nodes)} nodes: {start_str} → {end_str}")

        prices_df = downloader.download_all_prices(
            nodes, start_str, end_str,
            market='DAM',
            rate_limit_delay=2.0
        )

        if len(prices_df) > 0:
            # Save with date stamp
            filename = f"incremental_{end_date.strftime('%Y%m%d')}.pkl"
            output_path = os.path.join(INCREMENTAL_DIR, filename)
            prices_df.to_pickle(output_path)
            logger.info(f"✅ Saved {len(prices_df)} records → {filename}")
        else:
            logger.warning("No new data downloaded")

    except Exception as e:
        logger.error(f"Daily download failed: {e}", exc_info=True)


def job_finetune_weekly():
    """Combine incremental data and fine-tune model"""
    logger.info("=" * 50)
    logger.info("JOB: Weekly fine-tune")
    logger.info("=" * 50)

    try:
        import pandas as pd
        import glob

        # Collect all incremental files from the past week
        pattern = os.path.join(INCREMENTAL_DIR, 'incremental_*.pkl')
        files = sorted(glob.glob(pattern))

        if not files:
            logger.info("No incremental data found, skipping fine-tune")
            return

        # Combine
        dfs = [pd.read_pickle(f) for f in files]
        combined = pd.concat(dfs, ignore_index=True).drop_duplicates()
        logger.info(f"Combined {len(files)} files → {len(combined)} records")

        if len(combined) < 100:
            logger.info("Insufficient data for fine-tuning (<100 records)")
            return

        # Build features
        from geo_features import build_training_dataset

        plants_path = os.path.join(DOWNLOADS_DIR, 'power_plants.pkl')
        plants_df = pd.read_pickle(plants_path) if os.path.exists(plants_path) else None

        training_path = os.path.join(INCREMENTAL_DIR, 'finetune_training.pkl')
        training_df = build_training_dataset(
            combined,
            plants_df=plants_df,
            output_path=training_path
        )

        if len(training_df) < 50:
            logger.info("Insufficient training records after feature engineering")
            return

        # Fine-tune
        from finetune_geo import finetune_model

        predictor, metrics = finetune_model(
            new_data_path=training_path,
            model_dir=MODELS_DIR,
            epochs=30,
            lr=0.0001
        )

        if predictor:
            logger.info(f"✅ Fine-tune complete: MAE=${metrics['mae']:.2f}, R²={metrics['r2']:.4f}")

            # Archive processed files
            archive_dir = os.path.join(INCREMENTAL_DIR, 'archived')
            os.makedirs(archive_dir, exist_ok=True)
            for f in files:
                os.rename(f, os.path.join(archive_dir, os.path.basename(f)))
            logger.info(f"Archived {len(files)} incremental files")

    except Exception as e:
        logger.error(f"Weekly fine-tune failed: {e}", exc_info=True)


def main():
    logger.info("=" * 70)
    logger.info("SMART GRID SCHEDULER SERVICE")
    logger.info("=" * 70)
    logger.info(f"Data dir: {DATA_DIR}")
    logger.info(f"Models dir: {MODELS_DIR}")
    logger.info("")
    logger.info("Schedule:")
    logger.info("  Daily  03:00 → Download new CAISO prices")
    logger.info("  Weekly Sun 04:00 → Fine-tune model")
    logger.info("")

    scheduler = BlockingScheduler()

    # Daily download at 3:00 AM
    scheduler.add_job(
        job_download_daily,
        CronTrigger(hour=3, minute=0),
        id='daily_download',
        name='Daily CAISO price download'
    )

    # Weekly fine-tune on Sunday at 4:00 AM
    scheduler.add_job(
        job_finetune_weekly,
        CronTrigger(day_of_week='sun', hour=4, minute=0),
        id='weekly_finetune',
        name='Weekly model fine-tune'
    )

    logger.info("Scheduler started. Waiting for jobs...")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped.")


if __name__ == '__main__':
    main()
