import os
from faster_whisper import WhisperModel

# "base" or "tiny" uses ~300-500MB RAM (safe for 8GB laptops)
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
_model = None


def load_model():
  global _model
  if _model is None:
    print("loading model ....")
    # int8 quantization cuts RAM usage in half on CPU
    _model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    print("whisper model loaded successfully")
  return _model


def transcribe_chunk(chunk_path: str, translate: bool = False):
  model = load_model()
  task = "translate" if translate else "transcribe"
  segments, _ = model.transcribe(chunk_path, task=task)
  return " ".join(segment.text for segment in segments).strip()


def transcribe_all(chunks: list, translate: bool = False) -> str:
  full_transcript = ""
  for i, chunk in enumerate(chunks):
    print(f"transcribing chunk {i+1}")
    text = transcribe_chunk(chunk, translate=translate)
    full_transcript += text + " "
  print("transcription complete")
  return full_transcript.strip()
