import numpy as np
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path


OUTPUT_DIR = Path("Thesis_Output_Data")

TARGET_STEMS = ["bass", "drums", "vocals"]

def load_embedding(data_dir, stem):
    embedding = {}

    if not data_dir.exists():
        print(f"Error: Directory '{data_dir}' not found. Run pipeline first!")
        return{}

    for song_folder in data_dir.iterdir():
        if song_folder.is_dir():
            file_path = song_folder / f"{stem}_mean.npy"

            if file_path.exists():
                emb = np.load(file_path)

                embedding[song_folder.name] = emb.reshape(1, -1)
            else:
                print(f"WARNING: missing {stem} for {song_folder.name}")

    return embedding

def generate_compatibility(embedding, stem):
    song_name = list(embedding.keys())
    n_song = len(song_name)

    if n_song < 2:
        print(f"Not enough song to compare")
        return None
    

    compatibility_matrix = np.zeros((n_song, n_song))

    print(f"\n--- Compatibility Scores ({stem}) ---")

    for i in range(n_song):
        for j in range(n_song):
            name_a = song_name[i]
            name_b = song_name[j]

            emb_a = embedding[name_a]
            emb_b = embedding[name_b]

            score = np.corrcoef(emb_a.flatten(), emb_b.flatten())[0,1]
            compatibility_matrix[i, j] = score

            if i < j:
                print(f"{name_a} <--> {name_b}: {score:.4f}")
    BASELINE = 0.85

    compatibility_matrix = (compatibility_matrix - BASELINE) / (1.0 - BASELINE)

    compatibility_matrix = np.clip(compatibility_matrix, 0, 1)

    plt.figure(figsize=(10,8))
    sns.heatmap(
        compatibility_matrix,
        annot=True,
        xticklabels=song_name,
        yticklabels=song_name,
        cmap="coolwarm",
        vmin=0, vmax=1
    )

    plt.title(f"audio compatibility matrix ({stem})")
    plt.tight_layout()

    save_path = f"Compatibility_Graph_{stem}.png"
    plt.savefig(save_path)
    print(f"\nGraph saved to: {save_path}")
    plt.show()

    # Full matrix CSV (for reference)
    df = pd.DataFrame(compatibility_matrix, index=song_name, columns=song_name)
    csv_path = f"Compatibility_Scores_{stem}.csv"
    df.to_csv(csv_path)
    print(f"CSV saved to: {csv_path}")

    # Simplified pair-wise CSV (no duplicates, no self-comparisons)
    rows = []
    for i in range(n_song):
        for j in range(i + 1, n_song):
            rows.append({
                "Song A": song_name[i],
                "Song B": song_name[j],
                "Score": round(compatibility_matrix[i, j], 4)
            })
    df_pairs = pd.DataFrame(rows)
    return df_pairs

if __name__ == "__main__":
    all_pairs = []
    for stem in TARGET_STEMS:
        print(f"\n{'='*50}")
        print(f"Processing: {stem}")
        print(f"{'='*50}")
        data = load_embedding(OUTPUT_DIR, stem)
        df_pairs = generate_compatibility(data, stem)
        if df_pairs is not None:
            all_pairs.append(df_pairs.rename(columns={"Score": stem}))

    if all_pairs:
        combined = all_pairs[0]
        for df in all_pairs[1:]:
            combined = combined.merge(df, on=["Song A", "Song B"], how="outer")
        combined["Average"] = combined[TARGET_STEMS].mean(axis=1).round(4)
        combined = combined.sort_values("Average", ascending=False)
        combined.to_csv("Compatibility_All_Stems.csv", index=False)
        print(f"\nCombined CSV saved to: Compatibility_All_Stems.csv")

