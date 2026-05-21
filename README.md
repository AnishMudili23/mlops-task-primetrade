# MLOps Batch Pipeline — Rolling Mean Signal Generator

A production-style MLOps batch job that ingests OHLCV market data, computes a rolling mean on close prices, and generates a binary trading signal. Built to demonstrate reproducibility, observability, and Docker-first deployment.

---

## Overview

| Property | Detail |
|---|---|
| Dataset | 10,000 rows of BTC/USD OHLCV data (1-minute intervals, Jan 2024) |
| Signal Logic | `1` if `close > rolling_mean`, else `0` |
| Rolling Window | Configurable via `config.yaml` (default: 5) |
| Reproducibility | NumPy seed set from config before any computation |
| Output | Structured `metrics.json` + timestamped `run.log` |

---

## Project Structure

```
mlops-task/
├── run.py            # Main pipeline script
├── config.yaml       # Job configuration (seed, window, version)
├── data.csv          # Input OHLCV dataset (10,000 rows)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── metrics.json      # Sample output from a successful run
├── run.log           # Sample log from a successful run
└── README.md
```

---

## Quickstart — Local Run

### Prerequisites
- Python 3.9+
- pip

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run
```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

The pipeline will:
- Print the final metrics JSON to stdout
- Write structured logs to `run.log`
- Write machine-readable metrics to `metrics.json`

---

## Quickstart — Docker

### Prerequisites
- Docker Desktop installed and running

### Build
```bash
docker build -t mlops-task .
```

### Run
```bash
docker run --rm mlops-task
```

- Exit code `0` on success
- Exit code `1` on failure
- Final metrics JSON printed to stdout in both cases

---

## Configuration

Edit `config.yaml` to control job behaviour:

```yaml
seed: 42       # NumPy random seed — ensures deterministic runs
window: 5      # Rolling mean window size (number of rows)
version: "v1"  # Pipeline version tag (reflected in metrics output)
```

All fields are required. The job will fail with a clear error message if any are missing or invalid.

---

## Signal Logic

```
rolling_mean[i] = mean(close[i-window+1] : close[i])

signal[i] = 1  if close[i] > rolling_mean[i]
           = 0  otherwise
```

**NaN strategy:** The first `window - 1` rows do not have enough history to compute a rolling mean and are excluded from signal computation. With the default window of 5, this means 4 warm-up rows are skipped, giving `rows_processed = 9996` out of 10,000 total rows.

---

## Output

### `metrics.json` — Success
```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 37,
  "seed": 42,
  "status": "success"
}
```

### `metrics.json` — Error
```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

> `metrics.json` is always written — on both success and failure.

---

## Error Handling

The pipeline handles and reports all failure cases gracefully:

| Scenario | Behaviour |
|---|---|
| Config file not found | Writes error metrics, exits with code 1 |
| Invalid YAML format | Writes error metrics, exits with code 1 |
| Missing config fields | Writes error metrics, exits with code 1 |
| Input CSV not found | Writes error metrics, exits with code 1 |
| Empty CSV file | Writes error metrics, exits with code 1 |
| Missing `close` column | Writes error metrics, exits with code 1 |
| All `close` values null | Writes error metrics, exits with code 1 |

---

## Dependencies

```
pandas==2.1.4
numpy==1.26.4
pyyaml==6.0.1
```

---

## CLI Reference

```
python run.py --input <path> --config <path> --output <path> --log-file <path>

Arguments:
  --input       Path to input OHLCV CSV file
  --config      Path to YAML configuration file
  --output      Path to write metrics JSON output
  --log-file    Path to write detailed log file
```

No hardcoded paths — all inputs and outputs are specified at runtime.
