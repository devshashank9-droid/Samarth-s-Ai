"""Sovereign Voice Interface for Samarth's AI Workbench.

Provides 100% offline, local Speech-to-Text (STT) and Text-to-Speech (TTS):
- STT: Captures mic audio via sounddevice + soundfile + numpy with automatic
       gain normalization and forces English language mode to eliminate hallucinations.
- TTS: Synthesizes speech locally using pyttsx3 with Windows SAPI5 driver.
- Contextual Voice Filter: Intelligently condenses responses for comfortable
  listening, addressing the user as Sir (or Ma'am) and never reading raw code.
"""

from __future__ import annotations

import collections
import io
import logging
import re
import threading
import time
from typing import Callable, Optional

import numpy as np
import sounddevice as sd
import soundfile as sf

logger = logging.getLogger(__name__)


class ClapDetector:
    """Acoustic double-clap detector using peak transient and crest factor analysis.

    Identifies hand claps by their unique acoustic signature:
    - Extremely rapid rise time (transient peak)
    - High crest factor (peak-to-RMS ratio > 2.8)
    - Double clap timing: 2nd clap occurs between 0.15s and 0.85s after 1st clap
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_size: int = 512,
        min_clap_interval: float = 0.08,
        max_clap_interval: float = 1.10,
        on_double_clap: Optional[Callable[[], None]] = None,
        on_single_clap: Optional[Callable[[], None]] = None,
        sensitivity: str = "high",
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.min_clap_interval = min_clap_interval
        self.max_clap_interval = max_clap_interval
        self.on_double_clap = on_double_clap
        self.on_single_clap = on_single_clap
        self.sensitivity = sensitivity

        self._running = False
        self._paused = False
        self._thread: Optional[threading.Thread] = None
        self._last_clap_time = 0.0
        self._ambient_rms = 0.003
        self._prev_peak = 0.0
        self._lock = threading.Lock()

    def is_clap(self, chunk: np.ndarray) -> bool:
        """Analyze an audio frame to check if it exhibits clap acoustic properties."""
        if len(chunk) == 0:
            return False
        peak = float(np.max(np.abs(chunk)))
        rms = float(np.sqrt(np.mean(chunk**2))) + 1e-6
        crest_factor = peak / rms
        delta_peak = peak - self._prev_peak
        self._prev_peak = peak

        # Track rolling ambient RMS during quiet moments
        if peak < 0.02:
            self._ambient_rms = 0.95 * self._ambient_rms + 0.05 * rms

        # Adaptive threshold:
        # On laptop mic arrays (e.g. Intel SST), claps often produce peak between 0.010 - 0.035
        min_peak_floor = 0.010 if self.sensitivity == "high" else (0.015 if self.sensitivity == "normal" else 0.025)
        thresh = max(min_peak_floor, self._ambient_rms * 2.2)

        # Clap signature: sharp transient spike above ambient OR sudden peak jump
        is_transient = (peak > thresh) or (delta_peak > 0.008 and peak > 0.009)
        is_impulse = (crest_factor > 2.2) or (crest_factor > 1.8 and delta_peak > 0.008)

        return is_transient and is_impulse

    def process_chunk(self, chunk: np.ndarray) -> bool:
        """Process an audio chunk; returns True if double clap is detected."""
        if not self.is_clap(chunk):
            return False

        now = time.time()
        delta = now - self._last_clap_time

        # Ignore same-clap decay/reverberation (< 0.08s)
        if delta < self.min_clap_interval:
            return False

        if delta <= self.max_clap_interval:
            logger.info("Double clap detected! (interval: %.3fs)", delta)
            self._last_clap_time = 0.0
            if self.on_double_clap:
                try:
                    self.on_double_clap()
                except Exception as e:
                    logger.error("Error in on_double_clap callback: %s", e)
            return True
        else:
            logger.info("First clap detected! (peak: %.4f) Waiting for second clap...", self._prev_peak)
            self._last_clap_time = now
            if self.on_single_clap:
                try:
                    self.on_single_clap()
                except Exception as e:
                    logger.error("Error in on_single_clap callback: %s", e)
            return False

    def start(self) -> None:
        """Start background listener thread."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._paused = False
            self._thread = threading.Thread(target=self._run_listener, daemon=True)
            self._thread.start()
            logger.info("ClapDetector started in background.")

    def stop(self) -> None:
        """Stop background listener thread."""
        with self._lock:
            self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        logger.info("ClapDetector stopped.")

    def pause(self) -> None:
        """Pause acoustic monitoring (e.g. while recording speech or speaking)."""
        self._paused = True

    def resume(self) -> None:
        """Resume acoustic monitoring."""
        self._last_clap_time = 0.0
        self._paused = False

    @property
    def is_active(self) -> bool:
        """Return True if background acoustic monitoring is currently active and unpaused."""
        return self._running and not self._paused

    def _run_listener(self) -> None:
        """Continuously capture audio chunks and check for double claps when unpaused."""
        while self._running:
            if self._paused:
                time.sleep(0.1)
                continue
            try:
                with sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="float32",
                    blocksize=self.chunk_size,
                ) as stream:
                    while self._running and not self._paused:
                        try:
                            chunk, _ = stream.read(self.chunk_size)
                            if self._paused or not self._running:
                                break
                            chunk_flat = chunk.flatten()
                            if self.process_chunk(chunk_flat):
                                # Cool-down to prevent room reverb from triggering again
                                time.sleep(0.4)
                        except Exception as err:
                            if self._running and not self._paused:
                                logger.debug("Clap listener read error: %s", err)
                            time.sleep(0.05)
            except Exception as e:
                if self._running and not self._paused:
                    logger.warning("ClapDetector stream could not be opened: %s", e)
                time.sleep(0.5)



class VoiceInterface:
    """Offline, air-gapped voice capture and speech synthesis engine for Samarth's AI."""

    def __init__(
        self,
        model_size: str = "tiny.en",
        speech_rate: int = 170,
        sample_rate: int = 16000,
        default_duration: float = 5.0,
    ) -> None:
        self.model_size = model_size
        self.speech_rate = speech_rate
        self.sample_rate = sample_rate
        self.default_duration = default_duration

        self._whisper_model = None

    @property
    def whisper_model(self):
        """Lazy-load faster-whisper model on first audio transcription."""
        if self._whisper_model is None:
            from faster_whisper import WhisperModel

            logger.info("Initializing faster-whisper ('%s' model, int8 CPU)...", self.model_size)
            self._whisper_model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
            )
        return self._whisper_model

    def _get_tts_engine(self):
        """Initialize pyttsx3 engine with SAPI5 driver on Windows."""
        import pyttsx3

        engine = pyttsx3.init("sapi5")
        engine.setProperty("rate", self.speech_rate)
        try:
            engine.setProperty("volume", 1.0)
        except Exception:
            pass
        return engine

    def record_audio(
        self,
        duration: Optional[float] = None,
        progress_callback: Optional[Callable[[float, float], None]] = None,
        stop_check: Optional[Callable[[], Optional[str]]] = None,
    ) -> np.ndarray:
        """Capture microphone audio with automatic gain normalization.

        Args:
            duration: Number of seconds to record (default: 5.0s).
            progress_callback: Optional callback(elapsed, total) called periodically.
            stop_check: Optional callback returning 'cancel', 'finish', or None.

        Returns:
            Normalized 16kHz mono float32 numpy array.
        """
        rec_duration = duration if duration is not None and duration > 0 else self.default_duration
        total_samples = int(rec_duration * self.sample_rate)

        logger.info("Recording audio for %.1f seconds (%d samples at 16kHz)...", rec_duration, total_samples)

        # Record in 250ms chunks for smooth progress updating
        chunk_seconds = 0.25
        chunk_samples = int(chunk_seconds * self.sample_rate)
        recorded_chunks = []
        elapsed = 0.0

        with sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32") as stream:
            while elapsed < rec_duration:
                if stop_check:
                    action = stop_check()
                    if action == "cancel":
                        logger.info("Audio recording cancelled by user stop_check.")
                        return np.array([], dtype="float32")
                    elif action == "finish":
                        logger.info("Audio recording stopped early by user stop_check.")
                        break

                current_chunk_size = min(chunk_samples, total_samples - len(recorded_chunks) * chunk_samples)
                if current_chunk_size <= 0:
                    break
                chunk, _ = stream.read(current_chunk_size)
                recorded_chunks.append(chunk)
                elapsed += chunk_seconds
                if progress_callback:
                    try:
                        progress_callback(min(elapsed, rec_duration), rec_duration)
                    except Exception:
                        pass

        if not recorded_chunks:
            return np.array([], dtype="float32")

        audio = np.concatenate(recorded_chunks, axis=0).flatten()

        # Automatic Gain Normalization
        # Laptop microphones (Intel/Realtek arrays) often record at very low native peak levels (0.001 - 0.005)
        max_amp = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
        if max_amp > 0.0001:
            gain_multiplier = min(0.90 / max_amp, 400.0)
            audio = audio * gain_multiplier
            logger.debug("Normalized audio: peak was %.5f, boosted with %.1fx gain", max_amp, gain_multiplier)
        else:
            logger.warning("Microphone captured near-zero amplitude (max: %.6f).", max_amp)

        return audio

    def transcribe(self, audio_data: np.ndarray) -> str:
        """Transcribe normalized audio numpy array to English text using faster-whisper."""
        if audio_data is None or len(audio_data) == 0:
            return ""

        # Check if audio is pure silence even after normalization
        if np.max(np.abs(audio_data)) < 0.01:
            logger.info("Audio is silent. Skipping transcription.")
            return ""

        # Write to in-memory WAV buffer
        buffer = io.BytesIO()
        sf.write(buffer, audio_data, self.sample_rate, format="WAV")
        buffer.seek(0)

        try:
            # Strictly enforce language='en' to prevent hallucinating foreign scripts (e.g. Tamil/Welsh)
            segments, _ = self.whisper_model.transcribe(
                buffer,
                language="en",
                beam_size=1,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=300),
                initial_prompt="Samarth AI assistant conversation. Inquiries about Samarth AI, Devill KK, python code, and files.",
            )

            text_parts = [segment.text.strip() for segment in segments]
            transcribed_text = " ".join(text_parts).strip()

            # Filter out any non-Latin / non-English hallucinated characters
            clean_text = re.sub(r"[^\x00-\x7F]+", "", transcribed_text).strip()

            logger.info("Transcribed text: '%s'", clean_text)
            return clean_text
        except Exception as e:
            logger.error("Whisper transcription error: %s", e)
            return ""

    def listen(
        self,
        duration: Optional[float] = None,
        progress_callback: Optional[Callable[[float, float], None]] = None,
        stop_check: Optional[Callable[[], Optional[str]]] = None,
    ) -> str:
        """Capture voice from microphone for duration and return clean transcribed string."""
        audio = self.record_audio(
            duration=duration,
            progress_callback=progress_callback,
            stop_check=stop_check,
        )
        return self.transcribe(audio)

    def record_audio_vad(
        self,
        max_wait_seconds: float = 8.0,
        silence_duration: float = 0.8,
        max_speech_seconds: float = 30.0,
        status_callback: Optional[Callable[[str, dict], None]] = None,
        stop_check: Optional[Callable[[], Optional[str]]] = None,
    ) -> np.ndarray:
        """Capture microphone audio with dynamic Voice Activity Detection (VAD).

        Waits for speech onset, records while speaking, and automatically stops
        when user finishes speaking (silence detected for `silence_duration` seconds).

        Args:
            max_wait_seconds: Max seconds to wait for speech onset before timing out.
            silence_duration: Consecutive seconds of silence that triggers stop.
            max_speech_seconds: Max allowed speech duration before forced cutoff.
            status_callback: Callback(event_type, metadata_dict) where event_type is:
                             'waiting', 'speaking', 'silence', 'timeout', 'cancelled'.
            stop_check: Optional callback returning 'cancel', 'finish', or None.

        Returns:
            Normalized 16kHz mono float32 numpy array.
        """
        chunk_samples = 1024  # 64ms chunks at 16kHz
        chunk_duration = chunk_samples / self.sample_rate

        pre_roll = collections.deque(maxlen=6)
        speech_chunks = []

        is_speaking = False
        silence_accumulated = 0.0
        speech_elapsed = 0.0
        wait_start = time.time()

        ambient_samples = []
        speech_threshold = 0.008

        if status_callback:
            status_callback("waiting", {"max_wait": max_wait_seconds})

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=chunk_samples,
            ) as stream:
                while True:
                    if stop_check:
                        action = stop_check()
                        if action == "cancel":
                            logger.info("VAD audio recording cancelled by stop_check.")
                            if status_callback:
                                status_callback("cancelled", {})
                            return np.array([], dtype="float32")
                        elif action == "finish":
                            logger.info("VAD audio recording finished early by stop_check.")
                            if status_callback:
                                status_callback("silence", {"reason": "user_stop"})
                            break

                    chunk, _ = stream.read(chunk_samples)
                    chunk_flat = chunk.flatten()
                    chunk_rms = float(np.sqrt(np.mean(chunk_flat**2)))
                    chunk_peak = float(np.max(np.abs(chunk_flat)))

                    if not is_speaking:
                        if len(ambient_samples) < 5:
                            ambient_samples.append(chunk_rms)
                            if len(ambient_samples) == 5:
                                ambient_rms = np.mean(ambient_samples)
                                speech_threshold = max(0.006, ambient_rms * 2.8)
                                logger.debug(
                                    "Calibrated ambient RMS: %.5f, speech_threshold: %.5f",
                                    ambient_rms,
                                    speech_threshold,
                                )
                            pre_roll.append(chunk_flat)
                            continue

                        pre_roll.append(chunk_flat)

                        # Speech onset check: RMS above threshold and peak distinct from quiet
                        if chunk_rms > speech_threshold and chunk_peak > 0.012:
                            is_speaking = True
                            speech_chunks.extend(pre_roll)
                            speech_chunks.append(chunk_flat)
                            logger.info("Speech onset detected! (rms=%.5f, thresh=%.5f)", chunk_rms, speech_threshold)
                            if status_callback:
                                status_callback("speaking", {"rms": chunk_rms})
                        else:
                            if (time.time() - wait_start) > max_wait_seconds:
                                logger.info("VAD timeout: no speech detected in %.1fs", max_wait_seconds)
                                if status_callback:
                                    status_callback("timeout", {})
                                break
                    else:
                        speech_chunks.append(chunk_flat)
                        speech_elapsed += chunk_duration

                        # Check for trailing silence
                        silence_cutoff = speech_threshold * 0.75
                        if chunk_rms < silence_cutoff and chunk_peak < 0.015:
                            silence_accumulated += chunk_duration
                            if silence_accumulated >= silence_duration:
                                logger.info("User finished speaking. Silence detected: %.2fs", silence_accumulated)
                                if status_callback:
                                    status_callback("silence", {"duration": silence_accumulated})
                                break
                        else:
                            silence_accumulated = 0.0
                            if status_callback:
                                status_callback("speaking", {"elapsed": speech_elapsed, "rms": chunk_rms})

                        if speech_elapsed >= max_speech_seconds:
                            logger.info("Reached maximum speech duration (%.1fs)", max_speech_seconds)
                            if status_callback:
                                status_callback("silence", {"reason": "max_duration"})
                            break

        except Exception as e:
            logger.error("VAD Audio recording error: %s", e)

        if not speech_chunks:
            return np.array([], dtype="float32")

        audio = np.concatenate(speech_chunks, axis=0).flatten()

        # Automatic Gain Normalization
        max_amp = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
        if max_amp > 0.0001:
            gain_multiplier = min(0.90 / max_amp, 400.0)
            audio = audio * gain_multiplier
            logger.debug("Normalized VAD audio: peak was %.5f, boosted with %.1fx gain", max_amp, gain_multiplier)
        else:
            logger.warning("Microphone captured near-zero amplitude (max: %.6f).", max_amp)

        return audio

    def listen_vad(
        self,
        max_wait_seconds: float = 8.0,
        silence_duration: float = 0.8,
        status_callback: Optional[Callable[[str, dict], None]] = None,
        stop_check: Optional[Callable[[], Optional[str]]] = None,
    ) -> str:
        """Capture voice dynamically on speech and stop on silence, then transcribe."""
        audio = self.record_audio_vad(
            max_wait_seconds=max_wait_seconds,
            silence_duration=silence_duration,
            status_callback=status_callback,
            stop_check=stop_check,
        )
        return self.transcribe(audio)

    def create_clap_detector(
        self,
        on_double_clap: Optional[Callable[[], None]] = None,
        on_single_clap: Optional[Callable[[], None]] = None,
        sensitivity: str = "high",
    ) -> ClapDetector:
        """Create and return a ClapDetector instance configured for this voice interface."""
        return ClapDetector(
            sample_rate=self.sample_rate,
            on_double_clap=on_double_clap,
            on_single_clap=on_single_clap,
            sensitivity=sensitivity,
        )

    def test_microphone_levels(
        self,
        duration: float = 5.0,
        callback: Optional[Callable[[float, float, bool], None]] = None,
    ) -> dict:
        """Measure live microphone audio levels and test clap responsiveness.

        Args:
            duration: Duration in seconds to monitor.
            callback: Optional callback(peak, rms, is_clap_detected) called per frame.

        Returns:
            Dict containing max_peak, avg_rms, and claps_detected count.
        """
        chunk_samples = 512
        detector = self.create_clap_detector(sensitivity="high")
        claps = 0
        peaks = []
        rmss = []

        start = time.time()
        with sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32", blocksize=chunk_samples) as stream:
            while (time.time() - start) < duration:
                chunk, _ = stream.read(chunk_samples)
                chunk_flat = chunk.flatten()
                peak = float(np.max(np.abs(chunk_flat)))
                rms = float(np.sqrt(np.mean(chunk_flat**2)))
                peaks.append(peak)
                rmss.append(rms)

                detected = detector.is_clap(chunk_flat)
                if detected:
                    claps += 1

                if callback:
                    callback(peak, rms, detected)

                time.sleep(0.01)

        return {
            "duration": duration,
            "max_peak": max(peaks) if peaks else 0.0,
            "avg_rms": float(np.mean(rmss)) if rmss else 0.0,
            "claps_detected": claps,
        }

    def speak(self, text: str) -> None:
        """Synthesize text into speech via pyttsx3 SAPI5 driver."""
        cleaned = self._clean_text_for_speech(text)
        if not cleaned:
            return

        try:
            engine = self._get_tts_engine()
            engine.say(cleaned)
            engine.runAndWait()
            engine.stop()
        except Exception as e:
            logger.error("Text-to-speech error: %s", e)

    def format_spoken_response(self, intent: str, text: str, honorific: str = "Sir") -> str:
        """Apply contextual voice filtering so code or large trees are never read aloud."""
        intent_upper = (intent or "").upper()

        # Check if text is an identity response
        if "samarth's ai" in text.lower() and "devill kk" in text.lower():
            return (
                f"{honorific}, my name is Samarth's AI. "
                "I was developed by Devill KK assisted by Shashank Dev, and co-assisted by team Code Samarth. "
                f"I am ready to serve you, {honorific}."
            )

        if intent_upper == "CODING":
            return (
                f"{honorific}, I have generated the code and validated it in the sandbox. "
                "The verified script is ready on your screen."
            )

        if intent_upper == "FILE_SEARCH" or "|--" in text or "\\--" in text or "```text" in text:
            return f"{honorific}, I found the files you requested. Would you like me to read the list aloud?"

        if intent_upper == "FILE_EDIT":
            return (
                f"{honorific}, I have prepared the file edit proposal and generated a confirmation ticket. "
                "Please review the diff on screen and confirm to apply changes."
            )

        # For GENERAL or RAG_QUERY: speak direct conversational answer, condensed to ~3 sentences
        clean_ans = self._strip_citations_and_metadata(text)
        clean_ans = re.sub(
            r"(?i)\b(a\s+)?sovereign(,?\s+air-gapped)?\s+(ai\s+)?(assistant|system|workbench)\b",
            "Samarth's AI",
            clean_ans,
        )
        clean_ans = re.sub(
            r"(?i)\b(a\s+)?sovereign\s+ai\b",
            "Samarth's AI",
            clean_ans,
        )
        sentences = re.split(r"(?<=[.!?])\s+", clean_ans.strip())

        spoken = " ".join(sentences[:3]) if len(sentences) > 3 else clean_ans
        if spoken and not (spoken.startswith("Sir") or spoken.startswith("Ma'am")):
            spoken = f"{honorific}, " + spoken
        return spoken

    def _clean_text_for_speech(self, text: str) -> str:
        """Strip markdown syntax, emojis, code blocks, URLs, and file paths before TTS."""
        if not text:
            return ""

        # Remove fenced code blocks
        t = re.sub(r"```[\s\S]*?```", "", text)

        # Remove inline code `...`
        t = re.sub(r"`[^`]*`", "", t)

        # Remove URLs
        t = re.sub(r"https?://\S+|www\.\S+", "", t)

        # Remove absolute Windows paths or UNIX paths
        t = re.sub(r"[a-zA-Z]:\\[^\s]+|/[a-zA-Z0-9_\-\./]+", "", t)

        # Remove markdown headers (#, ##), bold (**), italic (*, _)
        t = re.sub(r"#{1,6}\s*", "", t)
        t = re.sub(r"[*_~]{1,3}", "", t)

        # Remove blockquotes and list markers
        t = re.sub(r"^>\s*", "", t, flags=re.MULTILINE)
        t = re.sub(r"^[\s\-\*•]+\s*", "", t, flags=re.MULTILINE)

        # Strip emojis and non-ASCII characters to keep SAPI5 speech clean
        t = re.sub(r"[^\x00-\x7F]+", "", t)

        # Normalize whitespace
        t = re.sub(r"\s+", " ", t).strip()
        return t

    def _strip_citations_and_metadata(self, text: str) -> str:
        """Remove citation tags and footer source lists from RAG responses."""
        t = re.sub(r"\[Source \d+[^\]]*\]", "", text)
        t = re.sub(r"---[\s\S]*$", "", t)
        t = re.sub(r"\*\*Grounded Knowledge Sources:\*\*[\s\S]*$", "", t)
        return self._clean_text_for_speech(t)
