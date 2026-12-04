"""Finding the end of a command: a voice activity detector's probabilities,
in three bands.

Silero and microVAD run on the same audio, because each is deaf to things
the other hears: a child's commands were 0.3 s of speech to Silero and a
third speech to microVAD.

A chunk at ``speech_threshold`` or above is speech and one below
``silence_threshold`` is silence; between the two it is neither, and changes
nothing. A quiet voice dips into the middle band while it is still talking:
when everything short of speech counted as silence, those dips ran the count
down and cut the command off part way through.

The command begins after ``speech_seconds`` of speech in a row -- before
then, silence starts the count over -- and ends after enough silence, which
speech restarts only after ``resume_seconds`` in a row, so a cough pauses
the count rather than resetting it. How much silence ends it grows with the
speech before it: a short command is over soon after it stops, and a long
one, whose speaker is more likely to be pausing to think, is given longer.
The sensitivity a person chose in Home Assistant moves the whole curve.

microVAD is believed when it calls a chunk speech and Silero is not sure it
is silence, and not otherwise. It can lift a chunk Silero was unsure of; it
cannot overrule Silero. After the wake word on a Satellite1, microVAD called
the room speech, 0.4 to 0.94, for over a second while Silero scored it
below 0.1; and once the speech stops its probabilities fall slowly, through
the middle band for half a second or more over a fan's hum. Believed, the
first started commands in the pause before anything was said, which the
pause then ended, and the second held commands open.

Silero hears each chunk raised by a gain of its own (``Boost``), since it
misses speech far below full scale. A gain for the whole run did that too,
but it clipped loud speech, which Silero scores lower, and it raised room
noise into the middle band, where it holds the count and the command never
ends. So the gain stops where a chunk's peak would pass ``BOOST_PEAK``, and
is not applied at all near the quietest the run has been. microVAD hears the
audio as it came: near the room's level the gain changes from one chunk to
the next, and microVAD scored a quiet "light on" ~0.85 as it came and ~0.05
raised.

The satellite's wake sound, when the microphone hears it, arrives just after
the split at close to full scale, and is held back from both detectors
until it has died away. Silero hearing it scored speech behind it ~0.05
instead of ~0.73 for the rest of the run.

The wake word audio -- which the app has, because the whole run is streamed
-- does two things. It warms Silero, which started cold at the split scored
a command said straight after the wake word ~0.4 against ~0.8 having heard
it all along. And it tells the gain how quiet the room is before the command
has started.

The detectors, the warm start and the timeouts are the Voice Labs
endpointer's, minus speaker identification. The bands, the start, Silero's
gain, the chime and the growing silence are from local_openai_stt, a
speech-to-text integration that finds the end of speech itself, where they
were measured against Silero alone. Replayed over its captures, this ends
commands where it does: within 0.22 s, and at the median at the same place.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .protocol import BYTE_RATE, SAMPLE_WIDTH

_LOGGER = logging.getLogger(__name__)

WAKE_SECONDS = 1.2
"""How much audio before the split holds the wake word.

Silero is warmed on this much rather than on the whole pre-roll: what came
earlier says nothing about how the command will sound.
"""

SETTLE_SECONDS = 0.2
"""After a warm start, the chunks that count for nothing: what Silero
carries over from the wake word lasts ~0.15 s, and a pause after the wake
word must not end a command not yet said."""

CHIME_PEAK = 0.25
CHIME_WINDOW_SECONDS = 0.128
"""A chunk peaking at ~-12 dBFS within this long of the split is the
satellite's wake sound, not the command. Measured on local_openai_stt's
captures: a chime peaks at -10 dBFS or louder in the first few chunks, and a
capture without one sits on the room, -35 dBFS or quieter."""

CHIME_DECAY = 0.03
CHIME_MAX_SECONDS = 0.6
"""The chime is held back from the detectors until it is 30 dB below its own
peak, or for this long at most, so that audio that never falls that far --
already compressed -- is not held back for good."""

HA_DEFAULT_SILENCE_SECONDS = 0.7
"""What Home Assistant sends for its default sensitivity. Relaxed is 1.25 and
aggressive 0.25."""

SHORT_COMMAND_SILENCE_SECONDS = 0.5
LONG_COMMAND_SILENCE_SECONDS = 1.25
"""The silence that ends a short command and a long one at Home Assistant's
default sensitivity. Another sensitivity moves both by as much as it differs
from the default, so the three choices keep their spacing, which is what
matters: the number is a promise about how long someone may pause.

Nothing is added for the detectors being slow to hear the speech stop.
Silero's probabilities fall a little after the speech does, but the curve
was measured on them; microVAD's fall later still, but only lengthen the
speech, never the silence. When microVAD's probabilities held the count too,
the same wait needed 0.3 s more."""

MIN_SILENCE_SECONDS = 0.3
MAX_SILENCE_SECONDS = 5.0

BOOST_MAX = 6.0
"""The most a chunk is raised for Silero."""

BOOST_PEAK = 0.5
"""~-6 dBFS: no chunk is raised past this peak. A flat 4x took speech at
-15 dBFS from ~0.5 to ~0.2 by clipping it."""

BOOST_GATE_DB = 10.0
BOOST_RAMP_DB = 6.0
"""A chunk this far above the quietest the run has been is raised in full,
and one ``BOOST_RAMP_DB`` less than that not at all. Some room noise already
scores in the middle band, and raised it stays there."""

BOOST_FLOOR_MIN_DB = -70.0
"""Quieter than this is not the room but a microphone switched off: some
satellites leave ~0.25 s of near-digital silence (-80 dBFS and below) after
the wake word, while their wake sound plays. Such a chunk is not raised and
does not lower the floor. When it did, the room behind the gap, at -55 to
-60 dBFS, was 10 dB above the floor and raised in full, and a noise in the
pause before the command that Silero scored ~0.1 as it came scored ~0.85."""


@dataclass(frozen=True)
class EndOfSpeech:
    """How the end of a command is found. Nothing here is user-facing: the
    one number a person chose arrives through ``for_silence_seconds``."""

    speech_threshold: float = 0.4
    silence_threshold: float = 0.16
    """Below this a chunk is silence; between the two it is neither."""

    speech_seconds: float = 0.3
    """Speech before the command has begun, with no silence in between:
    before then, a chunk of silence starts the count over. Home Assistant's
    segmenter and local_openai_stt wait as long. 0.2 s of speech in all,
    however far apart, started commands in the pause after the wake word --
    a noise there, or the end of the wake word itself -- and the pause then
    ended them before anything was said."""

    silence_seconds: float = 0.5
    """Silence that ends a short command."""

    long_silence_seconds: float = 1.25
    """Silence that ends a long one. Both are Home Assistant's default
    sensitivity, as ``for_silence_seconds`` makes it."""

    short_command_seconds: float = 1.5
    long_command_seconds: float = 4.0
    """Speech up to the first is a short command and from the second a long
    one; between the two the silence that ends it grows in a straight line."""

    resume_seconds: float = 0.1
    """Speech in a row that starts the silence over."""

    max_seconds: float = 15.0
    """The longest a command may be, matching Home Assistant's segmenter."""

    no_speech_seconds: float = 8.0
    """With no speech by then, nothing was said."""

    def silence_after(self, speech_seconds: float) -> float:
        """The silence that ends a command with this much speech in it."""
        if speech_seconds <= self.short_command_seconds:
            return self.silence_seconds
        if speech_seconds >= self.long_command_seconds:
            return self.long_silence_seconds
        part = (speech_seconds - self.short_command_seconds) / (
            self.long_command_seconds - self.short_command_seconds
        )
        return self.silence_seconds + part * (
            self.long_silence_seconds - self.silence_seconds
        )


def for_silence_seconds(silence_seconds: float) -> EndOfSpeech:
    """Settings for the silence Home Assistant asked for."""
    shift = silence_seconds - HA_DEFAULT_SILENCE_SECONDS
    return EndOfSpeech(
        silence_seconds=_clamp_silence(SHORT_COMMAND_SILENCE_SECONDS + shift),
        long_silence_seconds=_clamp_silence(LONG_COMMAND_SILENCE_SECONDS + shift),
    )


def _clamp_silence(seconds: float) -> float:
    return min(MAX_SILENCE_SECONDS, max(MIN_SILENCE_SECONDS, seconds))


class Boost:
    """Each chunk raised for Silero by a gain of its own: as far as
    ``BOOST_MAX``, never past ``BOOST_PEAK``, and not at all near the
    quietest chunk heard so far. Only Silero's copy is raised."""

    def __init__(self) -> None:
        self.floor_db: float | None = None
        """The quietest chunk heard so far, in dBFS."""

        self.gain = 1.0
        """What the last chunk was raised by."""

    def __call__(self, chunk: bytes) -> bytes:
        self.gain = 1.0
        samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32)
        peak = float(np.abs(samples).max()) if samples.size else 0.0
        if peak == 0.0:
            return chunk

        rms = math.sqrt(float(np.mean(np.square(samples, dtype=np.float64)))) / 32768.0
        level_db = 20.0 * math.log10(max(rms, 1e-9))
        if level_db < BOOST_FLOOR_MIN_DB:
            return chunk
        if (self.floor_db is None) or (level_db < self.floor_db):
            self.floor_db = level_db

        gain = min(BOOST_MAX, BOOST_PEAK * 32768.0 / peak)
        above_floor = level_db - self.floor_db
        ramp_from = BOOST_GATE_DB - BOOST_RAMP_DB
        if (gain <= 1.0) or (above_floor <= ramp_from):
            return chunk
        if above_floor < BOOST_GATE_DB:
            gain = 1.0 + (gain - 1.0) * (above_floor - ramp_from) / BOOST_RAMP_DB

        self.gain = gain
        # Capped by BOOST_PEAK, so nothing here can pass full scale
        return (samples * gain).astype("<i2").tobytes()


class Detector:
    """Each chunk's probability of speech, or None while it has nothing to
    say yet."""

    chunk_bytes: int

    def __call__(self, chunk: bytes) -> float | None:
        raise NotImplementedError


class SileroDetector(Detector):
    """pysilero-vad: 512 samples (32 ms) a chunk, each raised by ``Boost``
    before Silero hears it."""

    chunk_bytes = 512 * SAMPLE_WIDTH

    def __init__(self, vad: Any = None) -> None:
        if vad is None:
            from pysilero_vad import SileroVoiceActivityDetector

            vad = SileroVoiceActivityDetector()
        self._vad = vad
        self.boost = Boost()

    def __call__(self, chunk: bytes) -> float | None:
        return self._vad.process_chunk(self.boost(chunk))


class MicroDetector(Detector):
    """pymicro-vad: 160 samples (10 ms) a chunk, and nothing at all for its
    first 0.76 s while its window fills."""

    chunk_bytes = 160 * SAMPLE_WIDTH

    def __init__(self, vad: Any = None) -> None:
        if vad is None:
            from pymicro_vad import MicroVad

            vad = MicroVad()
        self._vad = vad

    def __call__(self, chunk: bytes) -> float | None:
        probability = self._vad.process_10ms(chunk)
        return None if probability < 0 else probability


class BothDetector(Detector):
    """Silero's answer for each of its chunks, unless microVAD calls the
    chunk speech: its likeliest 10 ms within the chunk at ``micro_speech``
    or above. Until microVAD's window has filled, Silero alone.

    Silero hears the chunk raised, and microVAD as it came.
    """

    chunk_bytes = SileroDetector.chunk_bytes

    def __init__(
        self,
        silero: SileroDetector | None = None,
        micro: MicroDetector | None = None,
    ) -> None:
        self.micro = micro if micro is not None else MicroDetector()
        self.silero = silero if silero is not None else SileroDetector()
        self.micro_speech = EndOfSpeech.speech_threshold
        """What microVAD has to reach to be believed: the speech threshold,
        which ``Endpointer`` sets."""
        self.silero_silence = EndOfSpeech.silence_threshold
        """Below this Silero is sure it is silence, and microVAD is not
        believed over it: the silence threshold, which ``Endpointer`` sets."""
        self._leftover = b""

    def __call__(self, chunk: bytes) -> float | None:
        silero = self.silero(chunk)
        self._leftover += chunk
        size, micro = self.micro.chunk_bytes, []
        while len(self._leftover) >= size:
            probability = self.micro(self._leftover[:size])
            self._leftover = self._leftover[size:]
            if probability is not None:
                micro.append(probability)
        heard = max(micro) if micro else None
        if silero is None:
            return heard
        if (
            (heard is not None)
            and (heard >= self.micro_speech)
            and (silero >= self.silero_silence)
        ):
            return max(silero, heard)
        return silero


def make_detector() -> Detector:
    """Both detectors, or Silero alone when microVAD is not installed."""
    try:
        return BothDetector()
    except ImportError:
        _LOGGER.warning("pymicro-vad is not installed; using Silero VAD alone")
        return SileroDetector()


def preload() -> None:
    """Pay the detectors' one-off costs before a run needs them.

    Importing pysilero-vad and running its first inference cost about 35 ms
    between them, once per process. A run does its work on the event loop,
    so that would be 35 ms the app spends not reading its socket, and Home
    Assistant gives up on a send after a second. Here it is 35 ms of
    startup, where nothing is waiting.
    """
    detector = make_detector()
    detector(b"\x00\x00" * (detector.chunk_bytes // 2))


class Endpointer:
    """Marks the start and the end of the command."""

    def __init__(
        self,
        settings: EndOfSpeech | None = None,
        warm: bytes = b"",
        detector: Detector | None = None,
    ) -> None:
        """``warm`` is the audio before the split: the wake word."""
        self.settings = settings or EndOfSpeech()
        self._detector = detector if detector is not None else make_detector()
        both = self._detector if isinstance(self._detector, BothDetector) else None
        if both is not None:
            both.micro_speech = self.settings.speech_threshold
            both.silero_silence = self.settings.silence_threshold
        silero = both.silero if both is not None else self._detector
        self._silero = silero if isinstance(silero, SileroDetector) else None
        self._chunk_seconds = self._detector.chunk_bytes / BYTE_RATE
        self._leftover = b""
        self._run = 0.0
        """Speech in a row, since the last silence."""
        self._settle = 0
        self._chime: str | None = "watching"
        """"watching" for the chime, "holding" it back, or None once past."""
        self._chime_peak = 0.0
        self._chime_held = 0.0
        self.chime_seconds = 0.0
        """How much of the command's start was the chime, held back."""
        self.speech_seconds = 0.0
        self.silence_seconds = 0.0
        self.elapsed = 0.0
        """Seconds of command audio judged."""
        self.speech_started_at: float | None = None
        """When the command began, in seconds from the split."""
        self.ended_at: float | None = None
        self.reason: str | None = None
        """Why it ended: "silence", "no_speech" or "max_seconds"."""
        if warm:
            self._warm(warm)

    @property
    def ended(self) -> bool:
        return self.ended_at is not None

    @property
    def floor_db(self) -> float | None:
        """How quiet the room is, as far as Silero's gain can tell."""
        return None if self._silero is None else self._silero.boost.floor_db

    def _warm(self, pcm: bytes) -> None:
        """Silero's state, and how quiet the room is, from the audio before
        the split, whose chunks count for nothing.

        Only Silero hears it: microVAD carried the wake word on for over a
        second, so a pause after it was speech that ended, and a command not
        yet said was over before it began.
        """
        silero = self._silero
        if silero is None:
            return
        size = silero.chunk_bytes
        pcm = pcm[len(pcm) % size :]
        for start in range(0, len(pcm), size):
            silero(pcm[start : start + size])
        self._settle = round(SETTLE_SECONDS / self._chunk_seconds)

    def process(self, pcm: bytes) -> bool:
        """Feed command audio; True once the command has ended."""
        self._leftover += pcm
        size = self._detector.chunk_bytes
        seconds = self._chunk_seconds
        settings = self.settings

        while len(self._leftover) >= size:
            chunk = self._leftover[:size]
            self._leftover = self._leftover[size:]
            held = self._chime is not None and self._hold_chime(chunk, seconds)
            probability = None if held else self._detector(chunk)
            self.elapsed += seconds

            if (self.speech_started_at is None) and (
                self.elapsed >= settings.no_speech_seconds - 1e-9
            ):
                return self._end("no_speech")
            if self.elapsed >= settings.max_seconds - 1e-9:
                return self._end("max_seconds")
            if probability is None:
                continue
            if self._settle:
                self._settle -= 1
                continue

            if probability >= settings.speech_threshold:
                self.speech_seconds += seconds
                self._run += seconds
                if self.speech_started_at is None:
                    if self.speech_seconds >= settings.speech_seconds - 1e-9:
                        self.speech_started_at = self.elapsed
                        _LOGGER.debug("Speech started %.2fs in", self.elapsed)
                elif self._run >= settings.resume_seconds - 1e-9:
                    self.silence_seconds = 0.0
            elif probability < settings.silence_threshold:
                self._run = 0.0
                if self.speech_started_at is None:
                    self.speech_seconds = 0.0
                else:
                    self.silence_seconds += seconds
                    wanted = settings.silence_after(self.speech_seconds)
                    if self.silence_seconds >= wanted - 1e-9:
                        return self._end("silence")
            # Between the two: neither speech nor silence, and nothing changes
        return False

    def _hold_chime(self, chunk: bytes, seconds: float) -> bool:
        """True while ``chunk`` is the satellite's wake sound, which the
        detectors are not to hear.

        Silero is recurrent, and a chime at close to full scale leaves it
        scoring ~0 for the rest of the run: behind one, a quiet command that
        scored 0.73 without it scored 0.05. microVAD still heard that
        command, but microVAD cannot overrule Silero, so the command never
        started. Held back, the chime never reaches Silero, which goes on
        from the wake word it was warmed on.
        """
        samples = np.frombuffer(chunk, dtype="<i2").astype(np.int32)
        peak = (float(np.abs(samples).max()) / 32768.0) if samples.size else 0.0
        if self._chime == "watching":
            if peak >= CHIME_PEAK:
                self._chime = "holding"
            else:
                if self.elapsed + seconds >= CHIME_WINDOW_SECONDS - 1e-9:
                    self._chime = None
                return False

        self._chime_peak = max(self._chime_peak, peak)
        self._chime_held += seconds
        if (peak <= self._chime_peak * CHIME_DECAY) or (
            self._chime_held >= CHIME_MAX_SECONDS - 1e-9
        ):
            # Past it: this chunk is heard, and speech heard before the chime
            # arrived is not the command's
            self._chime = None
            self.speech_seconds = 0.0
            return False
        self.chime_seconds += seconds
        return True

    def _end(self, reason: str) -> bool:
        self.ended_at = self.elapsed
        self.reason = reason
        _LOGGER.debug(
            "Command ended after %.2fs (%s: %.2fs speech, %.2fs silence of %.2fs)",
            self.elapsed,
            reason,
            self.speech_seconds,
            self.silence_seconds,
            self.settings.silence_after(self.speech_seconds),
        )
        return True
