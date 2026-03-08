import torch
import torchaudio
import torchopenl3
import numpy as np
import os
from pathlib import Path
from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS
from torchaudio.transforms import Fade

class AudioAnalysisPipeline:
    def __init__(self, output_dir="Thesis_Output_Data"):
        # FIX 1: 'is_available' (was 'id_available')
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"--- Pipeline Begin on {self.device} ---")
        
        # FIX 2: 'Path' with Capital P (was 'path')
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print("Loading Demucs Model...")
        self.bundle = HDEMUCS_HIGH_MUSDB_PLUS
        self.separator = self.bundle.get_model().to(self.device)
        self.sample_rate = self.bundle.sample_rate
        
        # FIX 3: Removed 'get_labels()' which caused an error. Hardcoded the list instead.
        self.source_names = ["drums", "bass", "other", "vocals"]

    def _separate_sources(self, mix, segment=10.0, overlap=0.1):
        batch, channels, length = mix.shape
        chunk_len = int(self.sample_rate * segment * (1 + overlap))
        start = 0
        end = chunk_len
        overlap_frames = overlap * self.sample_rate
        fade = Fade(fade_in_len=0, fade_out_len=int(overlap_frames), fade_shape="linear")

        final = torch.zeros(batch, len(self.source_names), channels, length, device=self.device)

        while start < length - overlap_frames:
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
                fade.fade_in_len = int(overlap_frames)
                start += int(chunk_len - overlap_frames)
            else:
                start += int(chunk_len * (1 - overlap))
            
            end = start + chunk_len
            if end >= length:
                fade.fade_out_len = 0
                
        return final

    def _get_l3_embeddings(self, audio_tensor):
        inp = audio_tensor.unsqueeze(0)
        emb, ts = torchopenl3.embed(
            audio=inp,
            sample_rate=self.sample_rate,
            model="mel128",
            content_type="music",
            embedding_size=512,
            hop_size=1.0, 
            verbose=False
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

        sources = self._separate_sources(wav_norm[None])[0]
        sources = sources * ref.std() + ref.mean()

        print("  -> Generating OpenL3 embeddings...")
        for i, source_name in enumerate(self.source_names):
            stem_audio = sources[i]
            wav_path = song_folder / f"{source_name}.wav"
            torchaudio.save(wav_path, stem_audio.cpu(), self.sample_rate)
            
            embeddings = self._get_l3_embeddings(stem_audio.cpu())
            np.save(song_folder / f"{source_name}_emb.npy", embeddings)
            np.save(song_folder / f"{source_name}_mean.npy", embeddings.mean(axis=0))

        print(f"  -> Done! Saved to: {song_folder}")

    def run_batch(self, input_folder):
        input_path = Path(input_folder)
        
        # FIX 4: 'exists()' with an 's' (was 'exist')
        if not input_path.exists():
            print(f"Error: Input folder '{input_folder}' not found.")
            return

        files = list(input_path.glob("*.wav")) + list(input_path.glob("*.mp3")) + list(input_path.glob("*.flac")) + list(input_path.glob("*.m4a"))
        print(f"Found {len(files)} files to process.")
        
        for f in files:
            try:
                self.process_file(f)
            except Exception as e:
                print(f"ERROR processing {f.name}: {e}")

if __name__ == "__main__":
    pipeline = AudioAnalysisPipeline(output_dir="Thesis_Output_Data")
    
    # UPDATE THIS PATH TO YOUR FOLDER
    MY_MUSIC_FOLDER = r"C:\Users\kichc\OneDrive\Documents\Thesis 3\Sample"
    
    pipeline.run_batch(MY_MUSIC_FOLDER)