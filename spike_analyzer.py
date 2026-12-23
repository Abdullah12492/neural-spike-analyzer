import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

def simulate_neuron(duration_sec=2.0, fs=1000, seed=42):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, duration_sec, int(duration_sec * fs), endpoint=False)
    voltage = -70.0 + rng.normal(0, 2.0, size=t.shape)
    spike_times = [
        0.25, 0.27, 0.295, 0.32,
        0.68,
        1.10, 1.125, 1.145, 1.17, 1.195,
        1.55, 1.78
    ]
    for st in spike_times:
        dt = t - st
        mask = (dt >= -0.002) & (dt <= 0.010)
        ap = 100.0 * np.exp(-((dt[mask]) ** 2) / (2 * 0.0012 ** 2)) - 12.0 * np.exp(-((dt[mask] - 0.004) ** 2) / (2 * 0.0025 ** 2))
        voltage[mask] += ap
    return t, voltage, fs

def analyze_spikes(t, voltage, fs, threshold_mv=-20.0, max_burst_isi_ms=40.0):
    min_distance_samples = int(0.005 * fs)
    peaks, _ = find_peaks(voltage, height=threshold_mv, distance=min_distance_samples)
    spike_times = t[peaks]
    firing_rate_hz = len(spike_times) / (t[-1] - t[0])
    isis_ms = np.diff(spike_times) * 1000.0
    mean_isi_ms = np.mean(isis_ms) if len(isis_ms) > 0 else 0.0
    bursts, current_burst = [], []
    for i, isi in enumerate(isis_ms):
        if isi <= max_burst_isi_ms:
            if not current_burst:
                current_burst.append(spike_times[i])
            current_burst.append(spike_times[i + 1])
        else:
            if len(current_burst) >= 3:
                bursts.append((current_burst[0], current_burst[-1], len(current_burst)))
            current_burst = []
    if len(current_burst) >= 3:
        bursts.append((current_burst[0], current_burst[-1], len(current_burst)))
    return {
        "peaks": peaks, "spike_times": spike_times,
        "firing_rate_hz": firing_rate_hz, "isis_ms": isis_ms,
        "mean_isi_ms": mean_isi_ms, "bursts": bursts
    }

def plot_results(t, voltage, results, threshold_mv=-20.0):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(t, voltage, color="#1f77b4", lw=1.0, label="Membrane Potential (mV)")
    ax1.axhline(threshold_mv, color="#d62728", linestyle="--", lw=1.0, label=f"Threshold ({threshold_mv} mV)")
    ax1.scatter(results["spike_times"], voltage[results["peaks"]], color="#d62728", zorder=5, s=30, label="Detected Spikes")
    for idx, (start, end, count) in enumerate(results["bursts"]):
        ax1.axvspan(start - 0.01, end + 0.01, color="#ffbb78", alpha=0.35, label="Detected Burst" if idx == 0 else None)
    ax1.set_title(f"Simulated Neural Recording | Firing Rate: {results['firing_rate_hz']:.1f} Hz | Bursts: {len(results['bursts'])}")
    ax1.set_ylabel("Voltage (mV)")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.3)
    ax2.hist(results["isis_ms"], bins=15, color="#2ca02c", edgecolor="black", alpha=0.75)
    ax2.set_title(f"Inter-Spike Interval (ISI) Distribution (Mean: {results['mean_isi_ms']:.1f} ms)")
    ax2.set_xlabel("ISI (ms)")
    ax2.set_ylabel("Count")
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("neural_analysis.png", dpi=150)
    print("Saved plot to neural_analysis.png")
    plt.show()

def main():
    t, voltage, fs = simulate_neuron()
    results = analyze_spikes(t, voltage, fs)
    print("=== Neural Spike Analysis Summary ===")
    print(f"Total spikes detected: {len(results['spike_times'])}")
    print(f"Mean firing rate:      {results['firing_rate_hz']:.2f} Hz")
    print(f"Mean ISI:              {results['mean_isi_ms']:.2f} ms")
    print(f"Bursts detected:       {len(results['bursts'])}")
    for i, (start, end, count) in enumerate(results["bursts"], 1):
        print(f"  Burst {i}: {start:.3f}s – {end:.3f}s ({count} spikes)")
    plot_results(t, voltage, results)

if __name__ == "__main__":
    main()
