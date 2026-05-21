"""
MLOps Batch Job — Rolling Mean Signal Generator
------------------------------------------------
Usage:
    python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="MLOps rolling-mean signal batch job")
    parser.add_argument("--input",    required=True, help="Path to input CSV (OHLCV)")
    parser.add_argument("--config",   required=True, help="Path to YAML config")
    parser.add_argument("--output",   required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path to log file")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_job")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def write_metrics(path: str, payload: dict):
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def write_error(path: str, version: str, message: str):
    write_metrics(path, {
        "version": version,
        "status": "error",
        "error_message": message,
    })


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    logger = setup_logging(args.log_file)

    start_ts = time.time()
    version  = "v1"   # fallback before config loads

    logger.info("=" * 60)
    logger.info("Job started at %s", datetime.now(timezone.utc).isoformat())
    logger.info("Args -> input=%s | config=%s | output=%s | log=%s",
                args.input, args.config, args.output, args.log_file)
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load + validate config
    # ------------------------------------------------------------------
    logger.info("Loading config: %s", args.config)

    if not os.path.isfile(args.config):
        msg = f"Config file not found: {args.config}"
        logger.error(msg)
        write_error(args.output, version, msg)
        sys.exit(1)

    try:
        with open(args.config) as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        msg = f"Failed to parse config YAML: {exc}"
        logger.error(msg)
        write_error(args.output, version, msg)
        sys.exit(1)

    if not isinstance(config, dict):
        msg = "Config must be a YAML mapping"
        logger.error(msg)
        write_error(args.output, version, msg)
        sys.exit(1)

    missing_keys = {"seed", "window", "version"} - config.keys()
    if missing_keys:
        msg = f"Config missing required fields: {sorted(missing_keys)}"
        logger.error(msg)
        write_error(args.output, version, msg)
        sys.exit(1)

    try:
        seed    = int(config["seed"])
        window  = int(config["window"])
        version = str(config["version"])
    except (TypeError, ValueError) as exc:
        msg = f"Invalid config field types: {exc}"
        logger.error(msg)
        write_error(args.output, version, msg)
        sys.exit(1)

    if window < 1:
        msg = f"'window' must be >= 1, got {window}"
        logger.error(msg)
        write_error(args.output, version, msg)
        sys.exit(1)

    np.random.seed(seed)
    logger.info("Config validated — version=%s | seed=%d | window=%d", version, seed, window)

    # ------------------------------------------------------------------
    # 2. Load + validate dataset
    # ------------------------------------------------------------------
    logger.info("Loading dataset: %s", args.input)

    if not os.path.isfile(args.input):
        msg = f"Input file not found: {args.input}"
        logger.error(msg)
        write_error(args.output, version, msg)
        sys.exit(1)

    try:
        df = pd.read_csv(args.input)
    except Exception as exc:
        msg = f"Failed to read CSV: {exc}"
        logger.error(msg)
        write_error(args.output, version, msg)
        sys.exit(1)

    if df.empty:
        msg = "Input CSV is empty"
        logger.error(msg)
        write_error(args.output, version, msg)
        sys.exit(1)

    if "close" not in df.columns:
        msg = f"Missing required column 'close'. Found: {list(df.columns)}"
        logger.error(msg)
        write_error(args.output, version, msg)
        sys.exit(1)

    if df["close"].isnull().all():
        msg = "Column 'close' contains only null values"
        logger.error(msg)
        write_error(args.output, version, msg)
        sys.exit(1)

    logger.info("Dataset loaded — %d rows, columns: %s", len(df), list(df.columns))

    # ------------------------------------------------------------------
    # 3. Rolling mean
    # Strategy: first (window-1) rows produce NaN and are excluded from
    # signal computation. All metrics are computed on valid rows only.
    # ------------------------------------------------------------------
    logger.info("Computing rolling mean on 'close' with window=%d", window)

    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()
    valid_df = df[df["rolling_mean"].notna()].copy()

    logger.info(
        "Rolling mean computed — %d valid rows (%d warm-up rows excluded)",
        len(valid_df), window - 1
    )

    # ------------------------------------------------------------------
    # 4. Signal: 1 if close > rolling_mean, else 0
    # ------------------------------------------------------------------
    logger.info("Generating binary signal (1 if close > rolling_mean, else 0)")

    valid_df["signal"] = (valid_df["close"] > valid_df["rolling_mean"]).astype(int)

    logger.info("Signal generated — first 10 values: %s", valid_df["signal"].head(10).tolist())

    # ------------------------------------------------------------------
    # 5. Metrics + timing
    # ------------------------------------------------------------------
    rows_processed = len(valid_df)
    signal_rate    = float(valid_df["signal"].mean())
    latency_ms     = int((time.time() - start_ts) * 1000)

    logger.info("--- Metrics Summary ---")
    logger.info("  rows_processed : %d", rows_processed)
    logger.info("  signal_rate    : %.4f", signal_rate)
    logger.info("  latency_ms     : %d ms", latency_ms)

    # ------------------------------------------------------------------
    # 6. Write metrics.json + print to stdout
    # ------------------------------------------------------------------
    metrics = {
        "version":        version,
        "rows_processed": rows_processed,
        "metric":         "signal_rate",
        "value":          round(signal_rate, 4),
        "latency_ms":     latency_ms,
        "seed":           seed,
        "status":         "success",
    }

    write_metrics(args.output, metrics)
    logger.info("Metrics written to: %s", args.output)

    print(json.dumps(metrics, indent=2))

    logger.info("Job completed successfully at %s", datetime.now(timezone.utc).isoformat())
    logger.info("=" * 60)
    sys.exit(0)


if __name__ == "__main__":
    main()
