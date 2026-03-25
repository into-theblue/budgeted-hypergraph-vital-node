# Final All-Dataset Runner

This folder contains the final batch scripts for running the full pipeline on all five datasets:

- `mag-geology`
- `mag-history`
- `dblp`
- `amazon`
- `stack-overflow`

## What each batch script runs

For each dataset, the script can run:

1. Mainline pipeline
   - nominal query cost
   - strict query cost
   - repeat ratio
   - vital-node identification
   - composite `Phi`
2. Mainline summary export
3. Explanatory analysis
   - pattern analysis
   - budget regime analysis
   - structure profile export
4. Importance consistency analysis

## Recommended usage

Run from the project root:

```powershell
D:\anaconda\python.exe .\final_all_datasets\run_all_datasets.py
```

Or run one dataset at a time:

```powershell
D:\anaconda\python.exe .\final_all_datasets\run_batch_mag_geology.py
D:\anaconda\python.exe .\final_all_datasets\run_batch_mag_history.py
D:\anaconda\python.exe .\final_all_datasets\run_batch_dblp.py
D:\anaconda\python.exe .\final_all_datasets\run_batch_amazon.py
D:\anaconda\python.exe .\final_all_datasets\run_batch_stack_overflow.py
```

## Notes

- Default parameters are set to the lighter experimental setting you have been using:
  - `min_r=100`
  - `max_r=1000`
  - `num_runs=30`
  - `k=100`
- You can edit the config block at the top of the script if you want a larger run.
- The script writes all outputs into the existing `results/` folder.
