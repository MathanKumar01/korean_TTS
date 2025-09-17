import torch
import numpy as np
import soundfile as sf
from transformers import pipeline
from deep_translator import GoogleTranslator
import datetime

# Step 1: Translation (English -> Korean)
english_text = "hello there"   # 👈 input in English
korean_text = GoogleTranslator(source="en", target="ko").translate(english_text)
print("🔤 Translated Korean:", korean_text)

# Step 2: Hugging Face Korean TTS
tts = pipeline(
    task="text-to-speech",
    model="facebook/mms-tts-kor",
    device="cpu"
)

output = tts(korean_text)

audio_array = output["audio"]
sampling_rate = output["sampling_rate"]

# Convert torch.Tensor -> numpy
if isinstance(audio_array, torch.Tensor):
    audio_array = audio_array.detach().cpu().numpy()

# Ensure correct shape: (samples,) or (samples, channels)
audio_array = np.array(audio_array, dtype=np.float32).squeeze()

# Generate output filename based on current time
current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = f"output_{current_time}.wav"

# Save the audio
sf.write(output_path, audio_array, sampling_rate, subtype="PCM_16")

print(f"✅ Audio saved to {output_path}")
