from logillm.core.adapters.types.models import AudioInput, ImageInput


def test_image_input_accepts_url_or_bytes():
    img = ImageInput(url="https://example.com/x.png")
    assert img.url.endswith(".png")
    assert img.data is None
    raw = ImageInput(data=b"\x89PNG\r\n\x1a\n...", media_type="image/png")
    assert raw.data is not None
    assert raw.media_type == "image/png"


def test_audio_input_accepts_url_or_bytes():
    aud = AudioInput(url="https://example.com/a.mp3")
    assert aud.url.endswith(".mp3")
    raw = AudioInput(data=b"ID3...", media_type="audio/mpeg")
    assert raw.media_type == "audio/mpeg"
