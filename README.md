# Adaptive RL Firewall

This project builds an adaptive firewall on top of `data.csv` using two reinforcement learning strategies:

- Deep Q-Learning
- Policy Gradient

It includes:

- feature extraction for network-flow records
- reward-driven firewall decisions (`ALLOW` or `BLOCK`)
- saved training metrics and summaries
- built-in visualization in a simple Tkinter desktop UI

## Run

```powershell
python app.py
```

## What the app does

- samples a manageable subset from the large `data.csv` dataset
- converts traffic rows into numeric firewall state vectors
- trains the selected RL agent
- evaluates the model on a held-out test split
- draws reward and F1 curves
- shows a confusion matrix and quick prediction preview

## Outputs

Training artifacts are written to `outputs/`:

- `dqn_model.npz`
- `policy_gradient_model.npz`
- `*_history.json`
- `*_history.csv`
- `*_summary.json`

## Notes

- The dataset is large, so the UI defaults to sampling instead of loading the full file.
- The implementation is self-contained and uses `numpy` and the Python standard library that are already available here.
