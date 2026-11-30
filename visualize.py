import mne
import matplotlib.pyplot as plt
import seaborn as sns


def psd_visualizatio(raw, raw_filtred):
    
    events, _ = mne.events_from_annotations(raw)
    epochs = mne.Epochs(raw, events, {"T1": 2, "T2": 3}, tmin=0.5, tmax=3.5,
                        baseline=None, preload=True)
    psd = {c: epochs[c].compute_psd(fmin=1, fmax=40) for c in ["T1", "T2"]}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, ch in zip(axes, ["C3", "C4"]):
        for c in ["T1", "T2"]:
            p, f = psd[c].get_data(picks=ch, return_freqs=True)   # (n_epochs, 1, n_freqs)
            ax.semilogy(f, p.mean(axis=0).squeeze(), label=c)
        ax.axvspan(8, 30, color="gray", alpha=0.15)
        ax.set_title(ch); ax.set_xlabel("Hz"); ax.legend()
    plt.show()


def plot_frequncy(raw, raw_filtred):
    raw.plot(duration=5, n_channels=30, title='Raw EEG Data', show=True, block=True)
    raw_filtred.plot(duration=5, n_channels=30, title='Filtered EEG Data', show=True, block=True)


def powerVSfrequency(epochs, channels=["C3", "C4"]):
    n_cols = 4
    # Calculate rows based on the number of columns (3)
    n_rows = len(channels) // n_cols + (len(channels) % n_cols > 0)
    
    psd = {c: epochs[c].compute_psd(fmin=1, fmax=40) for c in ["T1", "T2"]}
    
    # Create the grid
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*7, n_rows * 6), sharey=True)
    
    # .flatten() ensures we iterate over individual Axes objects one by one
    for ax, ch in zip(axes.flatten(), channels):
        for c in ["T1", "T2"]:
            p, f = psd[c].get_data(picks=ch, return_freqs=True)   # (n_epochs, 1, n_freqs)
            ax.semilogy(f, p.mean(axis=0).squeeze(), label=c)
            
        ax.axvspan(8, 30, color="gray", alpha=0.25)
        ax.set_title(ch)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(r"Power Spectral Density ($\mu V^2/Hz$)")
        ax.legend()
        
    plt.tight_layout()
    plt.show()


def plot_power_distribution(df, power_columns=["power_C3", "power_C4"]):
    n_cols = 4
    # Calculate rows based on the number of columns (3)
    n_rows = len(power_columns) // n_cols + (len(power_columns) % n_cols > 0)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*8, n_rows * 8))
    for ax, col in zip(axes.flatten(), power_columns):
        # one plot size(10, 8) for each channel
        sns.stripplot(data=df, x="label", y=col, ax=ax, order=[2, 3])   # one dot per trial
        sns.boxplot(data=df, x="label", y=col, ax=ax, fill=False, color="k")  # boxplot on top of stripplot
        ax.set_title(col)
    plt.tight_layout()
    plt.show()
