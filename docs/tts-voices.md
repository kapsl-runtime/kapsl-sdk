# TTS & Voice Embeddings

## Voice embeddings

`list_voices()` returns the names of the `.bin` voice files in the installed
`kapsl_sdk` package directory, and `load_voice(name)` returns one file's bytes
(raising `FileNotFoundError`, with the available names, for an unknown name).
The published wheels contain no voice files, so `list_voices()` returns an
empty list; load the Kokoro voice file you use yourself.

A voice file is a sequence of `float32` style vectors of dimension 256, one per
input token length. Reshaped as `(-1, 1, 256)`, `voices[i]` is the style vector
for an input of `i` tokens:

```python
import numpy as np

voices = np.fromfile("af_bella.bin", dtype=np.float32).reshape(-1, 1, 256)
```

## Kokoro TTS

Kokoro is an ONNX TTS model with three inputs and `float32` PCM output at
24 kHz:

| Name | Shape | dtype | Description |
|------|-------|-------|-------------|
| `input_ids` (primary) | `[1, T]` | `int64` | Token IDs of the text |
| `style` | `[1, 1, 256]` | `float32` | Style vector for this token length |
| `speed` | `[1, 1]` | `float32` | Speaking speed multiplier; 1.0 is normal, 0.8 slower, 1.2 faster |

```python
import wave
import numpy as np
from kapsl_sdk import KapslClient

client = KapslClient()

tokens = tokenizer.encode("Hello, welcome to Kapsl.")
input_ids = np.array([tokens], dtype=np.int64)

voices = np.fromfile("af_bella.bin", dtype=np.float32).reshape(-1, 1, 256)
style = voices[min(len(tokens), voices.shape[0] - 1)].reshape(1, 1, 256)
speed = np.array([[1.0]], dtype=np.float32)

data, shape, dtype = client.infer_tensor(
    model_id=0,
    shape=list(input_ids.shape),
    dtype="int64",
    data=input_ids.tobytes(),
    additional_inputs={
        "style": (list(style.shape), "float32", style.tobytes()),
        "speed": (list(speed.shape), "float32", speed.tobytes()),
    },
)
audio = np.frombuffer(data, dtype=np.float32).reshape(shape)

with wave.open("output.wav", "w") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)        # 16-bit
    wf.setframerate(24000)
    wf.writeframes((audio.flatten() * 32767).astype(np.int16).tobytes())
```
