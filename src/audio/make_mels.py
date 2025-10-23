
import librosa, numpy as np

SR=22050; N_FFT=1024; HOP=512; N_MELS=64

def wav_to_mel(path: str) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR)
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    S_db = librosa.power_to_db(S, ref=np.max)
    S_norm = (S_db + 80.0) / 80.0
    return S_norm.astype(np.float32)
