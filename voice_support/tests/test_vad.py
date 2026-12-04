"""Finding the end of a command, without a socket in the way."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from voice import vad  # noqa: E402

CHUNK_SECONDS = 0.01


class ScriptedDetector(vad.Detector):
    """Hears what the test wrote down: 10 ms a chunk, one probability each,
    the last repeating."""

    chunk_bytes = 160 * 2

    def __init__(self, probabilities):
        self._probabilities = list(probabilities) or [0.0]
        self.chunks = 0

    def __call__(self, chunk):
        index = min(self.chunks, len(self._probabilities) - 1)
        self.chunks += 1
        return self._probabilities[index]


def seconds(probability, duration):
    return [probability] * round(duration / CHUNK_SECONDS)


def endpoint(probabilities, settings=None):
    """Feed silence that the detector hears as ``probabilities``; the
    endpointer afterwards."""
    endpointer = vad.Endpointer(settings, detector=ScriptedDetector(probabilities))
    chunk = b"\x00\x00" * 160
    for _ in range(len(probabilities)):
        if endpointer.process(chunk):
            break
    return endpointer


def tone(dbfs_peak, chunks=1):
    """A 440 Hz tone peaking at ``dbfs_peak``, in 32 ms chunks."""
    samples = np.arange(512 * chunks)
    peak = 32767 * 10 ** (dbfs_peak / 20)
    wave = peak * np.sin(2 * math.pi * 440 * samples / 16000)
    return wave.astype("<i2").tobytes()


def peak_of(chunk):
    return int(np.abs(np.frombuffer(chunk, dtype="<i2").astype(np.int32)).max())


# ----------------------------------------------------------------------
# How much silence ends it


def test_home_assistants_default_is_the_default():
    assert vad.for_silence_seconds(0.7) == pytest.approx(vad.EndOfSpeech())


@pytest.mark.parametrize(
    ("asked", "short", "long"),
    [
        (0.7, 0.5, 1.25),  # default: local_openai_stt's own
        (1.25, 1.05, 1.8),  # relaxed
        (0.25, 0.3, 0.8),  # aggressive, and as little as it gets
    ],
)
def test_each_sensitivity_moves_the_whole_curve(asked, short, long):
    settings = vad.for_silence_seconds(asked)
    assert settings.silence_seconds == pytest.approx(short)
    assert settings.long_silence_seconds == pytest.approx(long)


def test_the_silence_stays_within_bounds():
    assert vad.for_silence_seconds(0.0).silence_seconds == vad.MIN_SILENCE_SECONDS
    assert vad.for_silence_seconds(10.0).long_silence_seconds == vad.MAX_SILENCE_SECONDS


def test_the_silence_grows_with_the_speech_before_it():
    settings = vad.EndOfSpeech()
    assert settings.silence_after(0.5) == pytest.approx(0.5)
    assert settings.silence_after(1.5) == pytest.approx(0.5)
    assert settings.silence_after(2.75) == pytest.approx((0.5 + 1.25) / 2)
    assert settings.silence_after(4.0) == pytest.approx(1.25)
    assert settings.silence_after(20.0) == pytest.approx(1.25)


def test_a_short_command_ends_sooner_than_a_long_one():
    short = endpoint(seconds(1.0, 1.0) + seconds(0.0, 3.0))
    long = endpoint(seconds(1.0, 5.0) + seconds(0.0, 3.0))
    assert short.reason == long.reason == "silence"
    assert short.ended_at == pytest.approx(1.0 + 0.5)
    assert long.ended_at == pytest.approx(5.0 + 1.25)


def test_a_pause_a_long_command_may_take_ends_a_short_one():
    pause = seconds(0.0, 1.2)
    short = endpoint(seconds(1.0, 1.0) + pause + seconds(1.0, 1.0) + seconds(0.0, 3.0))
    long = endpoint(seconds(1.0, 5.0) + pause + seconds(1.0, 1.0) + seconds(0.0, 3.0))
    assert short.ended_at == pytest.approx(1.0 + 0.5)
    assert long.ended_at == pytest.approx(5.0 + 1.2 + 1.0 + 1.25)


# ----------------------------------------------------------------------
# Speech, silence, and neither


def test_a_quiet_voice_in_the_middle_band_does_not_end_the_command():
    # 0.3 is short of speech, but not silence: this used to be 0.6 s of
    # speech and then silence, ended a second later
    endpointer = endpoint(seconds(1.0, 0.6) + seconds(0.3, 3.0) + seconds(0.0, 3.0))
    assert endpointer.reason == "silence"
    assert endpointer.ended_at == pytest.approx(0.6 + 3.0 + 0.5)


def test_the_middle_band_does_not_start_the_silence_over_either():
    endpointer = endpoint(
        seconds(1.0, 0.6) + seconds(0.0, 0.3) + seconds(0.3, 1.0) + seconds(0.0, 3.0)
    )
    # 0.3 s of silence before the middle band and 0.2 s after it
    assert endpointer.ended_at == pytest.approx(0.6 + 0.3 + 1.0 + 0.2)


def test_a_cough_pauses_the_silence_rather_than_resetting_it():
    endpointer = endpoint(
        seconds(1.0, 0.6) + seconds(0.0, 0.3) + seconds(1.0, 0.05) + seconds(0.0, 3.0)
    )
    assert endpointer.ended_at == pytest.approx(0.6 + 0.3 + 0.05 + 0.2)


def test_speech_in_a_row_starts_the_silence_over():
    endpointer = endpoint(
        seconds(1.0, 0.6) + seconds(0.0, 0.3) + seconds(1.0, 0.2) + seconds(0.0, 3.0)
    )
    assert endpointer.ended_at == pytest.approx(0.6 + 0.3 + 0.2 + 0.5)


def test_speech_starts_at_the_lower_threshold():
    endpointer = endpoint(seconds(0.45, 0.4) + seconds(0.0, 3.0))
    assert endpointer.speech_started_at == pytest.approx(0.3)


def test_speech_broken_by_silence_does_not_start_the_command():
    # 0.2 s at a time is never 0.3 s in a row: blips in the pause after the
    # wake word used to add up to a start, and the pause then ended it
    blips = (seconds(1.0, 0.2) + seconds(0.0, 0.3)) * 6
    endpointer = endpoint(blips + seconds(0.0, 6.0))
    assert endpointer.speech_started_at is None
    assert endpointer.reason == "no_speech"


def test_the_middle_band_does_not_break_speech_before_the_start():
    endpointer = endpoint(
        seconds(1.0, 0.2) + seconds(0.3, 0.2) + seconds(1.0, 0.1) + seconds(0.0, 3.0)
    )
    assert endpointer.speech_started_at == pytest.approx(0.5)


def test_nothing_said_ends_the_command():
    endpointer = endpoint(seconds(0.3, 9.0))
    assert endpointer.reason == "no_speech"
    assert endpointer.ended_at == pytest.approx(8.0)


# ----------------------------------------------------------------------
# What the detectors hear


def test_quiet_speech_is_raised_and_loud_speech_is_not_clipped():
    boost = vad.Boost()
    boost(tone(-60))  # the room

    quiet = boost(tone(-40))
    assert boost.gain == pytest.approx(vad.BOOST_MAX)
    assert peak_of(quiet) == pytest.approx(peak_of(tone(-40)) * vad.BOOST_MAX, rel=0.01)

    # Raised only as far as BOOST_PEAK: about 2.5x, not 6
    boost(tone(-14))
    assert boost.gain == pytest.approx(vad.BOOST_PEAK / 10 ** (-14 / 20), rel=0.01)

    loud = tone(-3)
    assert boost(loud) == loud
    assert boost.gain == 1.0


def test_the_room_is_not_raised():
    boost = vad.Boost()
    room = tone(-60)
    boost(room)
    assert boost(room) == room
    # 3 dB above the room is still the room
    assert boost(tone(-57)) == tone(-57)
    assert boost.gain == 1.0


def test_a_little_above_the_room_is_raised_a_little():
    boost = vad.Boost()
    boost(tone(-60))
    boost(tone(-53))  # 7 dB up: about half way through the ramp
    assert 1.0 < boost.gain < vad.BOOST_MAX
    assert boost.gain == pytest.approx(1.0 + (vad.BOOST_MAX - 1.0) / 2, rel=0.05)


def test_a_microphone_switched_off_does_not_set_the_floor():
    boost = vad.Boost()
    boost(tone(-60))
    floor = boost.floor_db
    for gap in (b"\x00\x00" * 512, b"\x01\x00" * 512, tone(-80)):
        assert boost(gap) == gap
        assert boost.gain == 1.0
        assert boost.floor_db == floor
    # So the room behind the gap is still the room
    assert boost(tone(-58)) == tone(-58)


def test_the_wake_word_tells_it_how_quiet_the_room_is():
    silero = FakeVad()
    wake = tone(-60, chunks=10) + tone(-20, chunks=20)
    endpointer = vad.Endpointer(warm=wake, detector=vad.SileroDetector(silero))
    assert endpointer.floor_db == pytest.approx(-63, abs=0.5)
    assert len(silero.heard) == 30


# ----------------------------------------------------------------------
# The two detectors together


class FakeVad:
    """Stands in for either model: answers what it was told, the last
    repeating, and keeps what it heard."""

    def __init__(self, answers=(0.0,)):
        self.answers = list(answers)
        self.heard = []

    def _answer(self, chunk):
        self.heard.append(chunk)
        return self.answers[min(len(self.heard), len(self.answers)) - 1]

    process_chunk = _answer
    process_10ms = _answer


def both(silero_answers, micro_answers):
    silero, micro = FakeVad(silero_answers), FakeVad(micro_answers)
    detector = vad.BothDetector(vad.SileroDetector(silero), vad.MicroDetector(micro))
    return detector, silero, micro


def test_silero_hears_the_chunk_raised_and_microvad_as_it_came():
    detector, silero, micro = both([0.0], [0.0])
    room, quiet = tone(-60), tone(-40)
    detector(room)
    detector(quiet)

    assert peak_of(silero.heard[1]) > 5 * peak_of(quiet)
    # microVAD's 10 ms chunks, end to end, are the audio as it came
    heard = b"".join(micro.heard)
    assert heard == (room + quiet)[: len(heard)]


@pytest.mark.parametrize(
    ("silero_says", "micro_says", "believed"),
    [
        (0.3, 0.3, 0.3),  # microVAD short of speech: Silero's answer
        (0.3, 0.6, 0.6),  # microVAD calls it speech, Silero unsure: believed
        (0.1, 0.95, 0.1),  # Silero sure it is silence: not believed
        (0.9, 0.6, 0.9),  # both call it speech: the likelier
        (0.3, -1.0, 0.3),  # microVAD's window not yet full
    ],
)
def test_microvad_is_believed_only_when_it_calls_a_chunk_speech(
    silero_says, micro_says, believed
):
    detector, _, _ = both([silero_says], [micro_says])
    assert detector(tone(-30)) == pytest.approx(believed)


def test_the_endpointer_says_what_microvad_has_to_reach_and_against_what():
    detector, _, _ = both([0.2], [0.45])
    settings = vad.EndOfSpeech(speech_threshold=0.5, silence_threshold=0.25)
    vad.Endpointer(settings, detector=detector)
    assert detector.micro_speech == 0.5
    assert detector.silero_silence == 0.25
    # Short of 0.5, and against a Silero now sure it is silence
    assert detector(tone(-30)) == pytest.approx(0.2)


# ----------------------------------------------------------------------
# The satellite's wake sound


class CountingDetector(ScriptedDetector):
    """A scripted detector in Silero's chunks, which keeps what it heard."""

    chunk_bytes = 512 * 2

    def __init__(self, probabilities):
        super().__init__(probabilities)
        self.heard = []

    def __call__(self, chunk):
        self.heard.append(chunk)
        return super().__call__(chunk)


def chime(peaks):
    """Chunks of tone peaking at each of ``peaks`` dBFS, in turn."""
    return b"".join(tone(peak) for peak in peaks)


def feed(endpointer, pcm):
    endpointer.process(pcm)
    return endpointer


def test_the_chime_is_held_back_from_the_detectors():
    detector = CountingDetector([0.0])
    wake_sound = chime([-35, -2, -1, -3, -8, -15, -25, -33])  # 30 dB down by the last
    endpointer = feed(vad.Endpointer(detector=detector), wake_sound + tone(-50, 10))

    # The first chunk, before it, is heard; the next six are not; the one 30
    # dB down is, and everything after
    assert len(detector.heard) == 1 + 1 + 10
    assert endpointer.chime_seconds == pytest.approx(6 * 0.032)
    # Held back, but still counted: timestamps are of the audio as it came
    assert endpointer.elapsed == pytest.approx(18 * 0.032)


def test_a_loud_start_after_the_first_few_chunks_is_the_command():
    detector = CountingDetector([0.0])
    command = tone(-50, 5) + chime([-3, -3, -3])
    endpointer = feed(vad.Endpointer(detector=detector), command)
    assert len(detector.heard) == 8
    assert endpointer.chime_seconds == 0.0


def test_audio_that_never_falls_is_held_back_only_so_long():
    detector = CountingDetector([0.0])
    endpointer = feed(vad.Endpointer(detector=detector), tone(-3, 40))
    assert endpointer.chime_seconds == pytest.approx(vad.CHIME_MAX_SECONDS, abs=0.032)
    assert len(detector.heard) == 40 - round(endpointer.chime_seconds / 0.032)


def test_speech_heard_before_the_chime_is_not_the_commands():
    # Speech in the first chunk, then the chime: the count starts over
    detector = CountingDetector([1.0, 0.0])
    endpointer = feed(
        vad.Endpointer(detector=detector), tone(-30) + chime([-2, -40]) + tone(-50, 3)
    )
    assert endpointer.speech_seconds == 0.0
