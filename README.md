# CEiT: Contextually Extended iTransformer

Query-based virtual sensing for heterogeneous spatial sensor networks.

CEiT estimates what a sensor would have read at a place where no sensor is installed. You give it the last 24 hours from whatever sensors you have, each with its 3D position and type, and ask for a position and a variable. It returns the 24-hour series at that point. The set of input sensors can change from one call to the next, and the model is not retrained when it does.

> Paper: *Contextually Extended iTransformer (CEiT) for query-based virtual sensing in dynamic spatial sensor networks* (under review, see [Citation](#citation))

**Contents:** [What it does](#what-it-does) · [Installation](#installation) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) · [Reproducing the results](#reproducing-the-results) · [Training](#training) · [Dataset](#dataset) · [Using your own building](#using-your-own-building) · [Known limitations](#known-limitations) · [Repository layout](#repository-layout) · [Citation](#citation)

## What it does

Suppose a room has nine temperature sensors and one fails. A model with a fixed input layout has to be rebuilt or retrained. With CEiT, you drop the failed sensor from the input list and query its position instead.

| Task | What you ask for | Command |
|---|---|---|
| Same-type virtual sensing | Temperature at a point, from the other temperature sensors | `make eval-same` |
| Cross-type prediction | Temperature at a point, from temperature, humidity, CO₂, and NH₃ sensors together | `make eval-cross` |
| Sensor importance | Which inputs the prediction relies on, read from the attention weights | `make eval-removal` |
| Sensor placement | The best subset of sensors for each sensor count, by exhaustive search | `make eval-placement` |
| Spatial field | A variable over a grid of points | [Query a grid](#query-a-grid) |

CEiT estimates values at other places in the same time window. It does not forecast the future.

## Installation

You need [uv](https://docs.astral.sh/uv/) and Python 3.11, 3.12, or 3.13. The locked PyTorch build (2.7.1, CUDA 11.8) has no wheel for newer Python versions, so name the version when you create the environment:

```bash
git clone https://github.com/bet-lab/ceit.git
cd ceit
uv sync --python 3.12
```

`make setup` runs a plain `uv sync`. Use it when your default Python is one of the three versions above.

The evaluation scripts and `setup_predictors` expect a CUDA GPU. To run on a CPU, build the predictor yourself with `device="cpu"`, as [`tests/test_result_consistency.py`](tests/test_result_consistency.py) does.

## Quick start

### 1. Download the trained model

```bash
mkdir -p outputs/checkpoints/full_ceit
curl -L -o outputs/checkpoints/full_ceit/best_swa_model.pth \
  https://github.com/bet-lab/ceit/releases/download/weights-v1/full_ceit_best_swa_model.pth
```

The [`weights-v1` release](https://github.com/bet-lab/ceit/releases/tag/weights-v1) also holds the ablation and Perceiver IO checkpoints and a `SHA256SUMS.txt`.

### 2. Predict at a point

This example takes four sensors of three types and asks for the temperature at a point given in millimetres.

```python
from ceit.optimization import setup_predictors
from ceit.sensor_index import physical_id

# Loads the checkpoint, fits the normalizer on the training period, reads the dataset
ceit, idw, feeder = setup_predictors(
    model_path="outputs/checkpoints/full_ceit/best_swa_model.pth",
    data_path="dataset/SmartFarmData",
)

query = dict(
    query_positions=[(8500, 2225, 1900)],   # (x, y, z) in mm, or a sensor ID such as "FDS001T04"
    query_types=["INT_TEMP"],               # a SensorType, its name, or its integer code
    start_time="2023-04-21",
    end_time="2023-04-23",
)
pred = ceit.predict(
    input_sensors=[physical_id(s) for s in ("T1", "T2", "H3", "C5")],
    **query,
)
truth = feeder.get_ground_truth(**query)    # the nearest real sensor of that type

error = pred["predicted_value"] - truth["ground_truth_value"]
print(f"RMSE: {(error ** 2).mean() ** 0.5:.2f} °C")   # RMSE: 0.26 °C
```

`pred` is a DataFrame with one row per half hour and the columns `timestamp`, `sensor_type`, `x`, `y`, `z`, `predicted_value`, and `query_index`. `idw` has the same `predict` interface, so you can compare against inverse-distance weighting with the same arguments.

The dataset names sensors by hardware ID (`FDS001T09`). The results use short labels that follow the 3 × 3 sensor layout (`T1`). `physical_id` and `display_label` convert between the two.

### Query a grid

A query list can hold any number of points. This one reconstructs a 5 × 5 temperature field:

```python
import numpy as np

points = [(float(x), float(y), 1900.0)
          for y in np.linspace(1000, 3450, 5)
          for x in np.linspace(1700, 8500, 5)]
inputs = [s for s in feeder.sensor_ids if s.startswith("FDS001T") and s != "FDS001T03"]

field = ceit.predict(inputs, points, ["INT_TEMP"] * len(points), "2023-04-21", "2023-04-22")
noon = field[field["timestamp"] == "2023-04-21 12:00"]
print(noon.pivot(index="y", columns="x", values="predicted_value"))
```

### Read the attention weights

```python
out = ceit.predict(
    input_sensors=[physical_id(s) for s in ("T1", "T2", "H3", "C5")],
    **query,
    return_attention=True,
    return_format="dict",
)
layer = out["attn_weights"][0][-1]   # first window, last layer: (batch, heads, tokens, tokens)
print(layer[0, :, -1, :4].mean(0))   # the query's attention to each of the four inputs
```

### Call the model directly

The model takes a dictionary of tensors. `N` (inputs) and `Q` (queries) are free. Only the window length is fixed.

| Key | Shape | Content |
|---|---|---|
| `input_values` | `(B, N, 48)` | Normalized readings, one row per sensor |
| `input_positions` | `(B, N, 3)` | Normalized x, y, z; `NaN` for a sensor without a position, such as a weather station |
| `input_types` | `(B, N)` | Type codes: 1 NH₃, 2 temperature, 3 humidity, 4 CO₂, 5 outdoor temperature, 6 outdoor humidity |
| `input_mask` | `(B, N)` | 1 for a sensor, 0 for padding |
| `query_positions` | `(B, Q, 3)` | Where to predict |
| `query_types` | `(B, Q)` | What to predict |
| `query_mask` | `(B, Q)` | 1 for a query, 0 for padding |

```python
import torch
from ceit import CEiT

model, _ = CEiT.load_model("outputs/checkpoints/full_ceit/best_swa_model.pth")
model.eval()

N, Q = 9, 4
batch = {
    "input_values": torch.rand(1, N, 48),
    "input_positions": torch.rand(1, N, 3),
    "input_types": torch.randint(1, 5, (1, N)),
    "input_mask": torch.ones(1, N, dtype=torch.long),
    "query_positions": torch.rand(1, Q, 3),
    "query_types": torch.randint(1, 5, (1, Q)),
    "query_mask": torch.ones(1, Q, dtype=torch.long),
}
with torch.no_grad():
    print(model(batch)["query_values"].shape)   # torch.Size([1, 4, 48])
```

## How it works

An iTransformer treats each variable's whole time series as one token. CEiT keeps that idea and adds two things to every token: where the sensor is and what it measures. A query is then a token that has a position and a type but no readings.

```mermaid
flowchart LR
    S["Sensors<br/>24 h of readings, position, type"] --> ST["Sensor tokens<br/>value + position + type"]
    QY["Queries<br/>position, type"] --> QT["Query tokens<br/>position + type"]
    ST --> E["Transformer encoder<br/>3 layers, 8 heads<br/>hierarchical attention mask"]
    QT --> E
    E --> O["Output MLP"]
    O --> P["24 h series<br/>for each query"]
```

- **Token embedding.** An MLP maps the 48 readings to a 768-dimensional vector. A linear layer maps the coordinates, and a lookup table maps the type. A sensor token is the sum of the three.
- **Hierarchical attention mask.** Sensor tokens attend to one another. A query token attends to the sensor tokens and to itself. Sensors never see queries, and queries never see one another, so adding a query does not change the other predictions.
- **Self-reference training (SRT).** In training, the sensors of each window are split at random into inputs and targets. With probability 0.435, a target is also given as an input. The model therefore learns both to reproduce a sensor it can see and to infer one it cannot.

The full model has 23.1 million parameters.

## Results

All numbers below are in [`results/`](results/) and come from the test period, 21 April to 13 May 2023. Each sensor is hidden in turn and predicted from the others, together with outdoor temperature and humidity. RMSE is averaged over the hidden sensors.

### Same-type virtual sensing

| Variable | Sensors tested | CEiT RMSE | IDW RMSE | Reduction |
|---|---:|---:|---:|---:|
| Temperature | 8 | 0.35 °C | 0.58 °C | 40.6% |
| Humidity | 8 | 1.33 %RH | 1.67 %RH | 20.5% |
| CO₂ | 9 | 145 ppm | 293 ppm | 50.6% |
| NH₃ | 6 | 0.12 ppm | 0.15 ppm | tied |

The NH₃ readings sit near the accuracy floor of the sensor, so we count that row as a tie.

The gain is an average, and it is not uniform. IDW has the lower error at 2 of the 8 temperature sensors, 4 of the 8 humidity sensors, and 4 of the 9 CO₂ sensors. At the centre of the room, where IDW can average neighbours on every side, it beats CEiT for all three variables. [`paper_results_spatial.json`](results/paper_results_spatial.json) lists every sensor.

### What each component contributes

| Model | Temperature (°C) | Humidity (%RH) | CO₂ (ppm) | NH₃ (ppm) |
|---|---:|---:|---:|---:|
| CEiT | 0.35 | 1.33 | 145 | 0.12 |
| Without type embedding | 0.53 | 1.96 | 199 | 0.14 |
| Without SRT | 0.40 | 1.64 | 180 | 0.16 |
| CEiT-P (Perceiver IO backbone) | 0.37 | 1.54 | 148 | 0.13 |

The type embedding is what allows different variables to be mixed. When all sensor types are given as input, the full model's temperature error stays near its same-type value (0.33 against 0.35 °C). Without the type embedding, it rises from 0.53 to 2.46 °C.

### Does attention point to the sensors that matter?

For each target, the three same-type inputs with the highest or the lowest attention are removed.

| Variable | All inputs | Top 3 removed | Bottom 3 removed |
|---|---:|---:|---:|
| Temperature (°C) | 0.35 | 0.55 | 0.34 |
| Humidity (%RH) | 1.33 | 1.90 | 1.31 |
| CO₂ (ppm) | 145 | 172 | 144 |

Removing the sensors that the model attends to most raises the error. Removing those it attends to least leaves it almost unchanged.

## Reproducing the results

1. Download the four checkpoints from the [`weights-v1` release](https://github.com/bet-lab/ceit/releases/tag/weights-v1), or train them with `make train-all`. Place each file as follows.

   | Release file | Path |
   |---|---|
   | `full_ceit_best_swa_model.pth` | `outputs/checkpoints/full_ceit/best_swa_model.pth` |
   | `no_type_best_swa_model.pth` | `outputs/checkpoints/no_type/best_swa_model.pth` |
   | `no_srt_best_swa_model.pth` | `outputs/checkpoints/no_srt/best_swa_model.pth` |
   | `perceiver_best_swa_model.pth` | `outputs/checkpoints/perceiver/best_swa_model.pth` |

2. Run the evaluations behind the tables above. Each takes less than half a minute on an RTX A5000.

   ```bash
   make eval-same eval-cross eval-removal
   make eval-ablation-no-type eval-ablation-no-type-cross eval-ablation-no-srt eval-perceiver
   ```

3. Check the outputs against the published numbers.

   ```bash
   make verify
   ```

`make verify` recomputes the full model's RMSE values and the paired Wilcoxon tests, and compares both with the published values. Six further tests cover checkpoints from before the first release and are skipped unless `LEGACY_CHECKPOINT_DIR` is set.

`make eval-placement` tries every sensor subset, 1,080 in all, and takes a few minutes. `make eval-paper-all` runs everything, including that search.

Raw outputs go to `outputs/`, which git ignores. `make curate`, `make relabel`, and `make curate-removal` turn them into the tracked files in `results/` and overwrite what is there. `make all` runs the whole pipeline from training to those files.

## Training

```bash
make train            # full model
make train-no-type    # without type embedding
make train-no-srt     # without self-reference training
make train-perceiver  # Perceiver IO backbone
make train-all        # all four in sequence, about 3 h on one GPU
make tune-ceit        # Optuna hyperparameter search; also tune-perceiver, tune-all
```

A run is defined by a YAML file, and any value can be overridden on the command line:

```bash
uv run python scripts/train.py --config configs/train.yaml \
  --model.d_model 512 --training.run_name ceit_d512
```

Set `training.run_name` when you change a value. The configs pin it, so a second run with the same name writes over the first one's checkpoints.

Training stops early on the validation loss. Once that loss stalls, the script starts stochastic weight averaging (SWA) and saves the best averaged model as `best_swa_model.pth`, the file the evaluations use. Progress goes to TensorBoard under `outputs/checkpoints/<run_name>/tensorboard`.

| Setting | Config key | Value |
|---|---|---|
| Embedding size | `model.d_model` | 768 |
| Encoder layers | `model.num_layers` | 3 |
| Attention heads | `model.num_heads` | 8 |
| Dropout | `model.dropout` | 0.27 |
| Input window | `data.window` | 48 steps (24 h) |
| Batch size | `data.batch_size` | 128 |
| Learning rate | `training.learning_rate` | 1.3 × 10⁻⁴ |
| SRT probability | `training.srt_prob` | 0.435 |

Deterministic mode is on by default. For bit-exact retraining, also run `export CUBLAS_WORKSPACE_CONFIG=:4096:8` first. A Gaussian Fourier position encoder is available through `model.use_gff`, and the published model does not use it.

## Dataset

[`dataset/SmartFarmData/`](dataset/SmartFarmData/) holds measurements from a commercial swine barn in Jeju, Republic of Korea, from 1 January to 30 June 2023. The room measures 10.2 × 4.45 × 3.53 m.

| Variable | Sensors | Column names |
|---|---:|---|
| Temperature | 9 | `FDS001T01` to `FDS001T09` |
| Humidity | 9 | `FDS001H01` to `FDS001H09` |
| CO₂ | 9 | `FDS001C01` to `FDS001C09` |
| NH₃ | 6 | `FDS010N01` to `FDS010N06` |
| Outdoor weather | 11 channels | `FDS016W01` to `FDS016W11`; the model uses temperature (`W01`) and humidity (`W02`) |

| File | Content |
|---|---|
| `thc_1m-6m.csv`, `ammonia_1m-6m.csv`, `weather_1m-6m.csv` | Readings with their original timestamps |
| `*_resampled.csv` | The same readings on a regular 5-minute grid; the code reads these |
| `sensor_positions.csv` | x, y, z of each indoor sensor, in mm |
| `sensor_mapping.csv` | Names and channels of all sensors |

The loader averages the readings to 30 minutes, masks known faults, smooths NH₃ with a 3-step moving average, and scales each variable by its 1% and 99% quantiles from the training period.

| Period (2023) | Use |
|---|---|
| 1 January to 9 April | Training |
| 10 to 13 April | Masked: sensor fault |
| 14 to 20 April | Validation |
| 21 April to 13 May | Test |
| From 1 June | Masked: sensor fault |

Two more faults are masked: temperature and humidity sensor 3 from 27 March, and NH₃ sensor 1 until 31 January. That is why eight sensors, not nine, are tested for temperature and humidity.

## Using your own building

The released weights were trained in one room, and this repository does not test them anywhere else. Plan to train on your own data. The model code is general. The data code is written for this barn, so change these places:

1. **Sensor types and names:** `SensorType` and `col_to_type` in `src/ceit/data.py`.
2. **Files and faults:** `load_merged_df`, `drop_useless_cols`, and `mark_fault_as_nan` in the same file.
3. **Room size:** the constants 10200, 4450, and 3530 (mm), which appear in `DataFeeder` in `data.py` and again at the top of `CEiTPredictor`'s module, `predict.py`. Keep the two the same.
4. **Positions and labels:** `sensor_positions.csv`, and the label table in `sensor_index.py`, which is checked against that file on import.
5. **Periods:** the `data` section of the training config, and the normalizer dates in `setup_predictors`.

## Known limitations

- `make eval-field` does not produce a usable field at present. It passes normalized coordinates to a function that expects millimetres, and its grid helper assumes a different sensor order, so all 961 points receive nearly the same value. [Query a grid](#query-a-grid) shows a way that works.
- The results come from one room and one test period in spring.
- `mark_fault_as_nan` and the room size are fixed in code, not in the config.

## Repository layout

```text
├── src/ceit/
│   ├── model.py            # CEiT, position encoders, attention mask
│   ├── perceiver.py        # CEiT-P, the Perceiver IO variant
│   ├── data.py             # Sensor types, loading, normalization, training dataset
│   ├── predict.py          # CEiTPredictor, IDWPredictor
│   ├── optimization.py     # setup_predictors, sensor-placement search
│   ├── interpolation.py    # Grid helper for field reconstruction
│   ├── metrics.py          # Error metrics
│   ├── sensor_index.py     # Hardware ID and layout label conversion
│   └── config.py           # Config classes, YAML and command-line overrides
├── scripts/                # train, tune, evaluate, paired_stats, curate_*
├── configs/                # train*, tune*, eval* YAML files
├── dataset/SmartFarmData/  # Sensor data
├── results/                # Published metrics
├── tests/
└── outputs/                # Checkpoints and raw evaluation outputs (not tracked)
```

## Citation

```bibtex
@article{choi2026ceit,
  title  = {Contextually Extended iTransformer (CEiT) for query-based virtual sensing in dynamic spatial sensor networks},
  author = {Choi, Wonjun and Lee, Sangwon and Shin, Hakjong and Kwak, Younghoon},
  year   = {2026},
  note   = {Under review; Code: https://github.com/bet-lab/ceit}
}
```

## License

Released under the [MIT License](LICENSE). Maintainer: Sangwon Lee (`lsw91.main@gmail.com`).
