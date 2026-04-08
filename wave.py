import torchaudio
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Connect to your existing data folder
OUTPUT_DIR = Path("Thesis_Output_Data")
TARGET_STEM = "drums"

# Type the exact folder names of the two songs you want to compare
SONG_A = "Frank Sinatra - My Way Of Life"
SONG_B = "Eagles - Hotel California (2013 Remaster)"
SONG_C = "Tyler The Creator - Like Him"

def plot_waveform_comparison(song_a, song_b, stem):
    path_a = OUTPUT_DIR / song_a / f"{stem}.wav"
    path_b = OUTPUT_DIR / song_b / f"{stem}.wav"

    if not path_a.exists() or not path_b.exists():
        print(f"Error: Could not find '{stem}.wav' for one or both songs. Check the folder names!")
        return

    print("Loading audio files...")
    # Load the extracted audio stems
    waveform_a, sr_a = torchaudio.load(path_a)
    waveform_b, sr_b = torchaudio.load(path_b)

    # Convert stereo to mono by averaging the left and right channels
    # This makes the graph much cleaner to read
    if waveform_a.shape[0] > 1:
        waveform_a = waveform_a.mean(dim=0, keepdim=True)
    if waveform_b.shape[0] > 1:
        waveform_b = waveform_b.mean(dim=0, keepdim=True)

    # Convert the PyTorch tensors back into standard math arrays
    wave_a_np = waveform_a.squeeze().numpy()
    wave_b_np = waveform_b.squeeze().numpy()

    # Calculate the exact time axis (in seconds) so the tracks align perfectly
    time_a = np.linspace(0, len(wave_a_np) / sr_a, num=len(wave_a_np))
    time_b = np.linspace(0, len(wave_b_np) / sr_b, num=len(wave_b_np))

    print("Drawing waveforms...")
    # Create the stacked graph
    # sharex=True and sharey=True ensure both boxes use the exact same scale
    fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True, sharey=True)
    fig.suptitle(f"Waveform Comparison: {stem.capitalize()} Stem", fontsize=16)

    # Draw Song A (Top Box)
    axs[0].plot(time_a, wave_a_np, color='#4A90E2', alpha=0.8) # Blue
    axs[0].set_title(song_a)
    axs[0].set_ylabel("Amplitude")
    axs[0].grid(True, alpha=0.3)

    # Draw Song B (Bottom Box)
    axs[1].plot(time_b, wave_b_np, color='#E24A4A', alpha=0.8) # Red
    axs[1].set_title(song_b)
    axs[1].set_ylabel("Amplitude")
    axs[1].set_xlabel("Time (seconds)")
    axs[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = f"Waveform_Compare_{stem}.png"
    plt.savefig(save_path, dpi=300) # High resolution for your thesis paper
    print(f"\nGraph successfully saved to: {save_path}")
    plt.show()

if __name__ == "__main__":
    plot_waveform_comparison(SONG_A, SONG_B, TARGET_STEM)