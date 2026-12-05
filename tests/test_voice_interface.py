"""Unit and Integration test suite for Sovereign Voice Interface.

Validates:
1. VoiceInterface initialization and properties.
2. Text cleaning for speech synthesis (strips markdown, code blocks, URLs, paths).
3. Contextual voice filter for CODING, FILE_SEARCH, FILE_EDIT, and GENERAL/RAG intents.
4. faster-whisper transcription from in-memory synthetic audio.
5. pyttsx3 speech synthesis execution without crashes.
"""

import io
import numpy as np
import pytest
import soundfile as sf

from backend.tools.voice_interface import VoiceInterface


@pytest.fixture
def voice():
    return VoiceInterface(model_size="tiny", speech_rate=170)


def test_1_voice_interface_initialization(voice):
    """Test 1: VoiceInterface initializes with valid defaults."""
    assert voice.model_size == "tiny"
    assert voice.speech_rate == 170
    assert voice.sample_rate == 16000


def test_2_clean_text_for_speech(voice):
    """Test 2: Markdown, code blocks, URLs, and file paths are stripped before speech."""
    dirty_text = """
### Title Header
Here is the solution:
```python
def add(a, b):
    return a + b
```
Check https://github.com/project or file C:\\Users\\devsh\\app.py.
**Important:** *Bold* and _italic_ text.
> Blockquote text here.
"""
    cleaned = voice._clean_text_for_speech(dirty_text)

    # Code block must be gone
    assert "def add" not in cleaned
    # Markdown syntax gone
    assert "###" not in cleaned
    assert "**" not in cleaned
    # URLs and absolute paths gone
    assert "https://" not in cleaned
    assert "C:\\Users" not in cleaned
    # Text content preserved
    assert "Here is the solution" in cleaned
    assert "Important" in cleaned


def test_3_contextual_voice_filter_coding(voice):
    """Test 3: CODING intent produces concise voice summary without raw code."""
    raw_response = """
### Coding Agent Execution Report
```python
class FibonacciCalculator:
    def compute(self, n):
        return 55
```
"""
    spoken = voice.format_spoken_response("CODING", raw_response)
    assert "class FibonacciCalculator" not in spoken
    assert "I have generated the code and validated it in the sandbox" in spoken


def test_4_contextual_voice_filter_tree_and_search(voice):
    """Test 4: FILE_SEARCH with directory tree produces concise voice summary."""
    tree_text = r"""
### Directory Structure
```text
AI/
|-- backend/
|   \-- config/
\-- run_cli.py
```
"""
    spoken = voice.format_spoken_response("FILE_SEARCH", tree_text)
    assert "|--" not in spoken
    assert "found the files you requested" in spoken.lower()


def test_5_contextual_voice_filter_general_truncation(voice):
    """Test 5: GENERAL / RAG responses longer than 3 sentences are truncated."""
    long_answer = (
        "Sentence one is clear. Sentence two provides additional detail. "
        "Sentence three elaborates on the concept. Sentence four should be truncated. "
        "Sentence five is completely omitted from speech."
    )
    spoken = voice.format_spoken_response("GENERAL", long_answer)
    assert "Sentence one is clear" in spoken
    assert "Sentence three elaborates on the concept" in spoken
    assert "Sentence four" not in spoken
    assert "Sentence five" not in spoken


def test_6_transcribe_audio_buffer(voice):
    """Test 6: faster-whisper transcribes audio from in-memory numpy array without error."""
    # Generate 1 second of silence / low noise (16kHz float32)
    sample_rate = 16000
    t = np.linspace(0, 1.0, sample_rate, dtype=np.float32)
    # 440 Hz soft beep
    audio = 0.05 * np.sin(2 * np.pi * 440 * t)

    transcription = voice.transcribe(audio)
    # Output should be a string (likely empty or quiet noise for a pure sine tone)
    assert isinstance(transcription, str)


def test_7_pyttsx3_engine_lifecycle(voice):
    """Test 7: SAPI5 TTS engine initializes and cleans up properly."""
    engine = voice._get_tts_engine()
    assert engine is not None
    # Verify voice.speak executes without exceptions
    voice.speak("")


def test_8_clap_transient_detection(voice):
    """Test 8: ClapDetector accurately distinguishes transient claps from continuous noise."""
    detector = voice.create_clap_detector()

    # Synthetic clap: sharp impulse spike decaying within 60 samples
    clap_frame = np.zeros(512, dtype=np.float32)
    clap_frame[10:12] = 0.5
    decay = np.exp(-np.linspace(0, 5, 50)) * 0.5
    clap_frame[12:62] = decay
    assert detector.is_clap(clap_frame) is True

    # Continuous noise / speech: low crest factor sine wave
    t = np.linspace(0, 512 / 16000, 512, dtype=np.float32)
    sine_frame = 0.2 * np.sin(2 * np.pi * 400 * t)
    assert detector.is_clap(sine_frame) is False


def test_9_clap_double_trigger_timing(voice):
    """Test 9: Two claps occurring 350ms apart trigger double-clap detection."""
    double_clap_detected = False

    def on_double():
        nonlocal double_clap_detected
        double_clap_detected = True

    detector = voice.create_clap_detector(on_double_clap=on_double)

    clap_frame = np.zeros(512, dtype=np.float32)
    clap_frame[10:12] = 0.45
    decay = np.exp(-np.linspace(0, 5, 50)) * 0.45
    clap_frame[12:62] = decay

    # First clap at t=100.0
    import time
    detector._last_clap_time = 100.0

    # Simulate second clap at t=100.35 (350ms later)
    # Monkeypatch time.time to return 100.35
    original_time = time.time
    try:
        time.time = lambda: 100.35
        res = detector.process_chunk(clap_frame)
        assert res is True
        assert double_clap_detected is True
    finally:
        time.time = original_time


def test_10_clap_single_or_slow_rejection(voice):
    """Test 10: Single clap or claps spaced too far apart (> 0.85s) do NOT trigger double clap."""
    double_clap_detected = False

    def on_double():
        nonlocal double_clap_detected
        double_clap_detected = True

    detector = voice.create_clap_detector(on_double_clap=on_double)

    clap_frame = np.zeros(512, dtype=np.float32)
    clap_frame[10:12] = 0.45

    import time
    original_time = time.time
    try:
        # First clap
        time.time = lambda: 100.0
        assert detector.process_chunk(clap_frame) is False
        assert double_clap_detected is False

        # Second clap 1.5 seconds later (too slow)
        time.time = lambda: 101.5
        assert detector.process_chunk(clap_frame) is False
        assert double_clap_detected is False
    finally:
        time.time = original_time


def test_11_vad_transcription_pipeline(voice):
    """Test 11: Dynamic VAD audio method handles empty/silent audio without error."""
    silent_audio = np.zeros(16000, dtype=np.float32)
    transcription = voice.transcribe(silent_audio)
    assert transcription == ""


def test_12_format_spoken_response_sanitizes_sovereign(voice):
    """Test 12: Residual mentions of sovereign assistant are sanitized in voice output."""
    raw_answer = "Sir, I am a sovereign, air-gapped AI assistant ready to assist."
    spoken = voice.format_spoken_response("GENERAL", raw_answer, honorific="Sir")
    assert "sovereign" not in spoken.lower()
    assert "air-gapped" not in spoken.lower()
    assert "Samarth's AI" in spoken


def test_13_clap_detector_active_state(voice):
    """Test 13: ClapDetector is_active accurately reflects unpaused running state."""
    detector = voice.create_clap_detector()
    assert detector.is_active is False
    detector.start()
    assert detector.is_active is True
    detector.pause()
    assert detector.is_active is False
    detector.resume()
    assert detector.is_active is True
    detector.stop()
    assert detector.is_active is False


def test_14_stop_check_cancel(voice, monkeypatch):
    """Test 14: stop_check returning 'cancel' instantly aborts and returns empty audio."""
    from unittest.mock import MagicMock
    mock_stream = MagicMock()
    monkeypatch.setattr("sounddevice.InputStream", MagicMock(return_value=mock_stream))
    mock_stream.__enter__.return_value = mock_stream

    result = voice.record_audio(duration=5.0, stop_check=lambda: "cancel")
    assert len(result) == 0


def test_15_stop_check_finish(voice, monkeypatch):
    """Test 15: stop_check returning 'finish' terminates recording early."""
    from unittest.mock import MagicMock
    mock_stream = MagicMock()
    mock_stream.read.return_value = (np.zeros((4000, 1), dtype=np.float32), False)
    monkeypatch.setattr("sounddevice.InputStream", MagicMock(return_value=mock_stream))
    mock_stream.__enter__.return_value = mock_stream

    call_count = 0

    def check():
        nonlocal call_count
        call_count += 1
        return "finish" if call_count > 1 else None

    result = voice.record_audio(duration=5.0, stop_check=check)
    assert len(result) == 4000



