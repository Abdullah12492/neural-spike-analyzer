# Neural Spike Train & Burst Analyzer

A Python tool for simulating noisy intracellular voltage traces, detecting action potentials with a refractory-period constraint, computing firing metrics, and identifying burst events.

## Features
- **Synthetic Trace Simulation:** Generates a noisy resting membrane potential (~-70 mV) with idealized action potential waveforms and Gaussian noise.
- **Spike Detection:** Uses `scipy.signal.find_peaks` with an amplitude threshold (`-20 mV`) and a `5 ms` refractory period.
- **Burst Detection:** Flags sequences of 3 or more consecutive spikes with an inter-spike interval (ISI) ≤ `40 ms`.
- **Visualization:** Outputs a two-panel figure showing the voltage trace with shaded burst windows and the ISI distribution histogram.

## Sample Output
![Neural Analysis](neural_analysis.png)

* **Total spikes detected:** 12
* **Mean firing rate:** 6.00 Hz
* **Mean ISI:** 139.09 ms
* **Bursts detected:** 2 (`0.250s–0.320s` with 4 spikes, `1.100s–1.195s` with 5 spikes)

## How to Run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python spike_analyzer.py
```
