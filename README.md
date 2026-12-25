# ASTRA-COMM
AI-assisted transmission scheduling for intermittent deep-space links (simulation only).

    pip install -r requirements.txt
    python test_simulator.py
    python run_experiments.py          # a few minutes; writes results/

- simulator.py: contacts, outages, packets, buffer, metrics
- prediction.py: link availability 5 minutes ahead
- schedulers.py: FIFO, static priority, greedy utility, prediction-only
- ppo.py: PPO in NumPy
- run_experiments.py: training, comparison, ablations, plots

Note: in the included run, static priority beats PPO. Numbers may differ slightly with other library versions.
