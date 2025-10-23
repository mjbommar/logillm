# Multimodal

Use `Image` and `Audio` types in signatures to handle non-text inputs.

Quick reference

| Type | Import | Example field |
|---|---|---|
| `Image` | `from logillm.core.signatures.types import Image` | `image: Image` |
| `Audio` | `from logillm.core.signatures.types import Audio` | `audio: Audio` |

Image example
```python
import asyncio
from logillm.core.predict import Predict
from logillm.core.signatures.types import Image
from logillm.providers import create_provider, register_provider


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    vision = Predict("image: Image -> description: str, objects: list[str]")
    img = Image.from_path("example.jpg")
    res = await vision(image=img)
    print(res.description)
    print(res.objects)


if __name__ == "__main__":
    asyncio.run(main())
```

Audio example
```python
import asyncio
from logillm.core.predict import Predict
from logillm.core.signatures.types import Audio
from logillm.providers import create_provider, register_provider


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    transcribe = Predict("audio: Audio -> transcript: str, language: str")
    audio = Audio.from_path("speech.mp3")
    res = await transcribe(audio=audio)
    print(res.transcript)
    print(res.language)


if __name__ == "__main__":
    asyncio.run(main())
```

Notes
- Provider support varies by model; consult model docs for multimodal capabilities.
- For large files, consider pre-processing (downsampling) to control cost and latency.
 - Use concise prompts; multimodal inputs increase token usage quickly.

Links
- Previous: [Demonstrations](../optimization/demos.md)
- Next: [Tools & Function Schemas](../multimodal/tools.md)
