import numpy as np
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity


OUTPUT_DIR = Path("Thesis_Output_Data")

TARGET_STEM = "other"

def load_embedding(data_dir):
    embedding = {}

    if not data_dir.exists():
        print(f"Error: Directory '{data_dir} not found. run pipeline first!")
        return{}

    for song_folder in data_dir.iterdir():
        if song_folder.is_dir():
            file_path = song_folder / f"{TARGET_STEM}_mean.npy"

            if file_path.exists():
                emb = np.load(file_path)

                embedding[song_folder.name] = emb.reshape(1, -1)
            else:
                print(f"WARNING: missing {TARGET_STEM} for {song_folder.name}")

    return embedding

def generate_compatibility(embedding):
    song_name = list(embedding.keys())
    n_song = len(song_name)

    if n_song < 2:
        print(f"Not enough song to compare")
        return        
    

    compatibility_matrix = np.zeros((n_song, n_song))

    print(f"\n--- Compatibility Scores ({TARGET_STEM}) ---")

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

    plt.title(f"audio compatibility matrix ({TARGET_STEM})")
    plt.tight_layout()

    save_path = f"Compatibility_Graph_{TARGET_STEM}.png"
    plt.savefig(save_path)
    print(f"\nGraph saved to: {save_path}")
    plt.show()

if __name__ == "__main__":
    print("Loading Data ...")
    data = load_embedding(OUTPUT_DIR)
    generate_compatibility(data)

