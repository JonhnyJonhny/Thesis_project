# Dependencies
import torch
import torchaudio
import torchopenl3
import numpy as np
import os
from pathlib import Path
from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS
from torchaudio.transforms import Fade

class AudioAnalysisPipeline:
    def __init__(self, output_dir = "Seperated"):
        #setup
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        
        print(f"--- Audio Processing Begin on {self.device} ---")
        
        #setup output directory
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        #Load Demucs
        print(f"Loading Demucs Model...")
        self.bundle = HDEMUCS_HIGH_MUSDB_PLUS
        self.separator = self.bundle.get_model().to(self.device)
        self.sample_rate = self.bundle.sample_rate
        self.source_names = ["drums", "bass", "other", "vocals"]

    def separate_sources(self, mix, segment=10.0, overlap=0.1):
        batch, channel, length = mix.shape
        chunk_len = int(self.sample_rate * segment * (1 + overlap))
        start = 0
        end = chunk_len
        overlap_frame = overlap * self.sample_rate
        fade = Fade(fade_in_len=0, fade_out_len=int(overlap_frame), fade_shape="linear")

        final = torch.zeros(batch, len(self.source_names), channel, length, device=self.device)

        while start < length - overlap_frame:
            chunk = mix[:, :, start:end]

            if chunk.shape[-1] < chunk_len:
                padding = chunk_len - chunk.shape[-1]
                chunk = torch.nn.functional.pad(chunk, (0, padding))

            with torch.no_grad():
                out = self.separator.forward(chunk)

            out = fade(out)

            if start + chunk_len > length:
                out = out[..., :length - start]

            final[:, :, :, start:start + out.shape[-1]] += out

            if start == 0:
                fade.fade_in_len = int(overlap_frame)
                start += int(chunk_len - overlap_frame)
            else:
                start += int(chunk_len * (1 - overlap))

            end = start + chunk_len
            if end >= length:
                fade.fade_out_len = 0

        return final

    def get_l3_embeddings(self, audio_tensor):
        inp = audio_tensor.unsqueeze(0)

        emb, ts = torchopenl3.get_audio_embedding(
            audio = inp,
            sr = self.sample_rate,
            input_repr = "mel128",
            content_type = "music",
            embedding_size=512,
            hop_size = 1.0,
            verbose = False,
        )

        return emb.numpy()[0]
    def process_file(self, file_path):
        print(f"\nProcessing: {file_path.name}")
        song_name = file_path.stem

        song_folder = self.output_dir / song_name
        song_folder.mkdir(exist_ok=True)

        wav, sr = torchaudio.load(file_path)

        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            wav = resampler(wav)

        wav = wav.to(self.device)

        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)

        ref = wav.mean(0)
        wav_norm = (wav - ref.mean()) / ref.std()

        print("  -> Separating Stems ...")
        sources = self.separate_sources(wav_norm[None])[0]

        sources = sources * ref.std() + ref.mean()

        print("  -> Generating OpenL3 Embedding...")

        for i, source_name in enumerate(self.source_names):
            stem_audio = sources[i]

            wav_path = song_folder / f"{source_name}.wav"
            torchaudio.save(wav_path, stem_audio.cpu(), self.sample_rate)

            embeddings = self.get_l3_embeddings(stem_audio.cpu())

            np.save(song_folder / f"{source_name}_emb.npy", embeddings)

            np.save(song_folder / f"{source_name}_mean.npy", embeddings.mean(axis=0))

        print(f"  ->DONE! save to: {song_folder}")

    def run_batch(self, input_folder):
        input_path = Path(input_folder)
        if not input_path.exists():
            print(f"Error: input folder {input_folder} not found!")
            return
        files = list(input_path.glob("*.wav")) + list(input_path.glob("*.mp3")) + list(input_path.glob("*.flac")) + list(input_path.glob("*.m4a"))
        print(f"Found {len(files)} files to process.")

        for f in files:
            try:
                self.process_file(f)
            except Exception as e:
                print(f"Error processing {f.name}: {e}")

    # --- EXECUTION ---
if __name__ == "__main__":
    BASE_DIR = Path(__file__).parent.resolve()
    OUTPUT_FOLDER = BASE_DIR / "Thesis_Output_Data"
    MY_MUSIC_FOLDER = BASE_DIR / "Sample"

    # 1. Run the AI Pipeline
    pipeline = AudioAnalysisPipeline(output_dir=OUTPUT_FOLDER)
    pipeline.run_batch(MY_MUSIC_FOLDER)

    # 2. INSTANTLY GENERATE THE GRAPH
    print("\n--- Audio Processing Complete! Generating Heatmap... ---")
    
    import Math 
    
    all_pairs = []
    for stem in Math.TARGET_STEMS:
        data = Math.load_embedding(OUTPUT_FOLDER, stem)
        df_pairs = Math.generate_compatibility(data, stem)
        if df_pairs is not None:
            all_pairs.append(df_pairs.rename(columns={"Score": stem}))

    if all_pairs:
        combined = all_pairs[0]
        for df in all_pairs[1:]:
            combined = combined.merge(df, on=["Song A", "Song B"], how="outer")
        import pandas as pd
        combined["Average"] = combined[Math.TARGET_STEMS].mean(axis=1).round(4)
        combined = combined.sort_values("Average", ascending=False)
        combined.to_csv("Compatibility_All_Stems.csv", index=False)
        print(f"\nCombined CSV saved to: Compatibility_All_Stems.csv")