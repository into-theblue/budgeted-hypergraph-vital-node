# Budget-Constrained Vital Node Identification in Hypergraphs

Code for hypergraph sampling and vital node identification under limited sampling budget, based on higher-order random walks and their non-backtracking variant.

## Overview

This project extends the original framework from:

`Sampling nodes and hyperedges via random walks on large hypergraphs`

The original code focused on:

- hypergraph random-walk sampling
- estimation of basic structural statistics
- comparison of query cost, estimation error, and repeat ratio

This repository extends that framework toward a downstream task:

- budget-constrained vital node identification in hypergraphs

Additional components in this version include:

- top-k vital node identification
- coverage analysis
- ranking instability analysis
- strict unique exposure cost
- composite indicator `Phi`
- pattern analysis and budget-regime analysis

## Features

- `HO-RW` and `NB-HO-RW` sampling
- vital node identification from sampled sub-hypergraphs
- evaluation with `Acc@K` and `F1@K`
- coverage and repeat-ratio analysis
- nominal and strict query-cost analysis
- final batch scripts for five datasets

## Repository structure

```text
.
|- hrw.py
|- hypergraph.py
|- sim.py
|- plot_mainline_figures.py
|- final_all_datasets/
|- data/
|  |- README.md
|- results/
|  |- README.md
|- requirements.txt
|- LICENSE
|- README.md
```

## Supported datasets

The code is prepared for the following five hypergraph datasets:

- `mag-geology`
- `mag-history`
- `dblp`
- `amazon`
- `stack-overflow`

Raw dataset files are not included in this repository.

Please place the required files in:

```text
data/
```

See [data/README.md](data/README.md) for the expected filenames.

## Installation

Create an environment and install the dependencies:

```powershell
pip install -r requirements.txt
```

## Quick start

Run a single dataset batch:

```powershell
python .\final_all_datasets\run_batch_dblp.py
```

Run all datasets:

```powershell
python .\final_all_datasets\run_all_datasets.py
```

## Output

Generated files will be written to:

```text
results/
```

Typical outputs include:

- summary CSV files
- analysis text files
- figures

The public repository keeps `results/` empty by default.

## Main files

- `hrw.py`: random-walk strategies and sampling-side utilities
- `hypergraph.py`: hypergraph structure, loading, and structural statistics
- `sim.py`: experiments and analysis pipeline
- `plot_mainline_figures.py`: plotting utilities
- `final_all_datasets/`: reproducible batch scripts

## Notes

- The repository does not ship large raw dataset files.
- If you want to reproduce the full experiments, prepare the original dataset files first.
- Batch scripts assume the dataset filenames match the names described in `data/README.md`.

## License

See [LICENSE](LICENSE).

