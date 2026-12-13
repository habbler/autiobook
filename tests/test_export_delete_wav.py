"""tests for export_audiobook delete_wav behavior."""

import json
import wave
from pathlib import Path

from autiobook.export import export_audiobook


def _write_silent_wav(path: Path, duration_s: float = 0.2, rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nframes = int(duration_s * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * nframes)


def _setup_book(tmp_path: Path) -> tuple[Path, Path]:
    workdir = tmp_path / "book"
    extract_dir = workdir / "extract"
    perform_dir = workdir / "perform"
    extract_dir.mkdir(parents=True)
    perform_dir.mkdir(parents=True)

    meta = {
        "title": "Test Book",
        "author": "Test Author",
        "chapters": [
            {"index": 1, "title": "Chapter 1", "filename_base": "01_Chapter_1"},
        ],
    }
    (extract_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    wav_path = perform_dir / "01_Chapter_1.wav"
    _write_silent_wav(wav_path)
    return workdir, wav_path


def test_export_keeps_wav_by_default(tmp_path: Path) -> None:
    workdir, wav_path = _setup_book(tmp_path)
    out_dir = workdir / "export"

    new, skipped = export_audiobook(workdir, out_dir, delete_wav=False)
    assert (new, skipped) == (1, 0)
    assert wav_path.exists()
    mp3_path = out_dir / "test-book" / "01_Chapter_1.mp3"
    assert mp3_path.exists() and mp3_path.stat().st_size > 0


def test_export_deletes_wav_after_mp3(tmp_path: Path) -> None:
    workdir, wav_path = _setup_book(tmp_path)
    out_dir = workdir / "export"

    new, skipped = export_audiobook(workdir, out_dir, delete_wav=True)
    assert (new, skipped) == (1, 0)
    assert not wav_path.exists()
    mp3_path = out_dir / "test-book" / "01_Chapter_1.mp3"
    assert mp3_path.exists() and mp3_path.stat().st_size > 0


def test_export_deletes_already_exported_wav(tmp_path: Path) -> None:
    workdir, wav_path = _setup_book(tmp_path)
    out_dir = workdir / "export"

    # First export without deleting wav
    assert export_audiobook(workdir, out_dir, delete_wav=False) == (1, 0)
    assert wav_path.exists()

    # Second export with delete_wav=True skips re-encoding and removes wav
    assert export_audiobook(workdir, out_dir, delete_wav=True) == (0, 1)
    assert not wav_path.exists()


def test_export_deletes_segment_wavs_and_respects_keep_hashes(tmp_path: Path) -> None:
    workdir, wav_path = _setup_book(tmp_path)
    seg_dir = wav_path.parent / "segments"
    seg_dir.mkdir(parents=True)

    seg_a = seg_dir / "aaaa.wav"
    seg_b = seg_dir / "bbbb.wav"
    seg_other = seg_dir / "cccc.wav"
    _write_silent_wav(seg_a)
    _write_silent_wav(seg_b)
    _write_silent_wav(seg_other)

    timing = {
        "version": 1,
        "sample_rate": 24000,
        "pause_ms": 500,
        "chunks": [
            {"hash": "aaaa", "start_s": 0.0, "end_s": 0.1, "text": "Hello."},
            {"hash": "bbbb", "start_s": 0.1, "end_s": 0.2, "text": "Yes."},
        ],
    }
    timing_path = wav_path.with_name(wav_path.name + ".timing.json")
    timing_path.write_text(json.dumps(timing), encoding="utf-8")

    out_dir = workdir / "export"
    assert export_audiobook(
        workdir,
        out_dir,
        delete_wav=True,
        keep_segment_hashes={"bbbb"},
    ) == (1, 0)

    assert not wav_path.exists()
    assert not seg_a.exists()
    assert seg_b.exists()  # kept because another chapter still needs it
    assert seg_other.exists()  # untouched because it doesn't belong to this chapter
