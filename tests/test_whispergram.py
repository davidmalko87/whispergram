# tests/test_whispergram.py - offline unit tests for the merge/mapping logic.
# Author: David Malko

"""Pure-logic tests that run without faster-whisper, ffmpeg, a GPU, or any model download.

The transcription dependency is injected as a fake callable, so the entire chat-to-transcript
mapping is exercised here. These tests are what CI runs on the Python 3.9-3.14 matrix.
"""

import errno
import json
import os
import re
import subprocess
import sys
import types

import pytest

import whispergram
from whispergram import (
    __version__,
    _Cache,
    _cache_key,
    _dedupe_output,
    _discover_chats,
    _fix_mojibake,
    _has_export_json,
    _ig_media_path,
    _normalize_instagram,
    _parse_args,
    _parse_selection,
    _photo_reader,
    _safe_name,
    _with_cache,
    build_transcript,
    count_jobs,
    extract_text,
    find_json,
    is_instagram_export,
    is_missing_media,
    main,
    make_transcriber,
    media_marker,
    run_menu,
)

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "sample_export")

# The exact merged output for the synthetic fixture under a dry run. Shared by the
# build_transcript test and the main() end-to-end test so the "lossless mapping" claim has
# a single, precise guard covering every documented media type.
EXPECTED_FIXTURE_LINES = [
    "[2026-06-20 12:33] Alex: hey, did you get the files?",
    "[2026-06-20 12:33] You: yep, check https://example.com thanks",
    "[2026-06-20 12:34] Alex (voice 6s): [not exported] | forwarded from Sam",
    "[2026-06-20 12:35] Alex (video-note 8s): [not exported]",
    "[2026-06-20 12:35] You (sticker OK)",
    "[2026-06-20 12:36] Alex (photo): the whiteboard from today",
    "[2026-06-20 12:36] You (animation)",
    "[2026-06-20 12:36] Alex (video)",
    "[2026-06-20 12:37] You (audio: Band - Song)",
    "[2026-06-20 12:37] Alex (file: report.pdf [not exported]): see this",
    "[2026-06-20 12:38] Alex (location)",
    "[2026-06-20 12:38] You (poll)",
    "[2026-06-20 12:38] Alex (contact)",
]


@pytest.fixture(autouse=True)
def _no_real_model(monkeypatch):
    """No test may load (or download) a model, also where faster-whisper is installed."""
    monkeypatch.setitem(sys.modules, "faster_whisper", None)


def fake_transcribe(path):
    """Stand-in for Whisper: deterministic, records nothing but the basename."""
    return f"<transcript of {os.path.basename(path)}>"


def fake_describe(path):
    """Stand-in for OCR: deterministic, returns synthetic 'image text'."""
    return f"<ocr of {os.path.basename(path)}>"


# --- extract_text: the three Telegram text shapes, defensively ------------------------
def test_extract_text_from_entities():
    msg = {"text_entities": [{"type": "plain", "text": "hello "},
                             {"type": "link", "text": "https://x.io"}]}
    assert extract_text(msg) == "hello https://x.io"


def test_extract_text_plain_string():
    assert extract_text({"text": "  just a string  "}) == "just a string"


def test_extract_text_mixed_list():
    msg = {"text": ["see ", {"type": "link", "text": "https://x.io"}, " now"]}
    assert extract_text(msg) == "see https://x.io now"


def test_extract_text_list_starts_with_entity():
    assert extract_text({"text": [{"type": "mention", "text": "@me"}, " hi"]}) == "@me hi"


def test_extract_text_entities_preferred_over_raw():
    msg = {"text": "ignored", "text_entities": [{"type": "plain", "text": "used"}]}
    assert extract_text(msg) == "used"


def test_extract_text_empty():
    assert extract_text({}) == ""
    assert extract_text({"text": ""}) == ""
    assert extract_text({"text_entities": []}) == ""


def test_extract_text_null_values_never_crash():
    assert extract_text({"text_entities": [{"type": "plain", "text": None}]}) == ""
    assert extract_text({"text": ["a", {"type": "link", "text": None}, "b"]}) == "ab"
    assert extract_text({"text": None}) == ""
    assert extract_text({"text_entities": [{"type": "plain"}]}) == ""  # 'text' key absent


def test_extract_text_non_dict_entity_does_not_crash():
    assert extract_text({"text_entities": ["bare", {"type": "plain", "text": "x"}]}) == "barex"


# --- is_missing_media -----------------------------------------------------------------
def test_missing_media_placeholder():
    assert is_missing_media("(File not included. Change data exporting settings to download.)", "x")


def test_missing_media_empty_field():
    assert is_missing_media("", "x")
    assert is_missing_media(None, "x")


def test_missing_media_nonexistent_path():
    assert is_missing_media("voice_messages/a.ogg", "/no/such/file.ogg")


def test_present_media(tmp_path):
    f = tmp_path / "a.ogg"
    f.write_bytes(b"not real audio")
    assert is_missing_media("a.ogg", str(f)) is False


# --- media_marker ---------------------------------------------------------------------
def test_marker_sticker():
    assert media_marker({"media_type": "sticker", "sticker_emoji": ":)"}) == "sticker :)"


def test_marker_sticker_without_emoji():
    assert media_marker({"media_type": "sticker"}) == "sticker"


def test_marker_photo():
    assert media_marker({"photo": "photos/p.jpg"}) == "photo"


def test_marker_animation_and_video():
    assert media_marker({"media_type": "animation"}) == "animation"
    assert media_marker({"media_type": "video_file"}) == "video"


@pytest.mark.parametrize("msg, expected", [
    ({"media_type": "audio_file", "performer": "Band", "title": "Song"}, "audio: Band - Song"),
    ({"media_type": "audio_file", "title": "Song"}, "audio: Song"),
    ({"media_type": "audio_file", "performer": "Band"}, "audio: file"),
    ({"media_type": "audio_file", "file_name": "clip.mp3"}, "audio: clip.mp3"),
    ({"media_type": "audio_file"}, "audio: file"),
])
def test_marker_audio_file_fallbacks(msg, expected):
    assert media_marker(msg) == expected


def test_marker_document():
    assert media_marker({"file_name": "report.pdf"}) == "file: report.pdf"


def test_marker_location_poll_contact_game_invoice():
    assert media_marker({"location_information": {"latitude": 1}}) == "location"
    assert media_marker({"place_name": "Cafe"}) == "location"
    assert media_marker({"poll": {"question": "q"}}) == "poll"
    assert media_marker({"contact_information": {"first_name": "S"}}) == "contact"
    assert media_marker({"game_title": "Chess"}) == "game"
    assert media_marker({"invoice_information": {"amount": 1}}) == "invoice"


def test_marker_generic_attachment():
    assert media_marker({"file": "x.bin", "thumbnail": "t.jpg"}) == "media"


def test_marker_none_for_plain_text():
    assert media_marker({"text": "hi"}) == ""


# --- build_transcript: the heart of the tool ------------------------------------------
def test_build_transcript_interleaving(tmp_path):
    audio = tmp_path / "voice_messages"
    audio.mkdir()
    (audio / "a.ogg").write_bytes(b"x")
    messages = [
        {"type": "message", "date": "2026-06-20T10:00:00", "from": "Alex",
         "text_entities": [{"type": "plain", "text": "morning"}]},
        {"type": "message", "date": "2026-06-20T10:01:00", "from": "Alex",
         "media_type": "voice_message", "duration_seconds": 5,
         "file": "voice_messages/a.ogg"},
        {"type": "message", "date": "2026-06-20T10:02:00", "from": "Bo",
         "media_type": "voice_message", "duration_seconds": 7,
         "file": "(File not included. Change data exporting settings to download.)"},
        {"type": "service", "action": "phone_call"},
    ]
    lines, stats = build_transcript(messages, str(tmp_path), fake_transcribe)
    assert lines == [
        "[2026-06-20 10:00] Alex: morning",
        "[2026-06-20 10:01] Alex (voice 5s): <transcript of a.ogg>",
        "[2026-06-20 10:02] Bo (voice 7s): [not exported]",
    ]
    assert stats["text"] == 1
    assert stats["transcribed"] == 1
    assert stats["missing"] == 1
    assert stats["service"] == 1


def test_missing_media_never_transcribed():
    """The transcriber must never be called for not-exported media."""
    calls = []

    def spy(path):
        calls.append(path)
        return "x"

    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "media_type": "voice_message",
                 "file": "(File not included. Change data exporting settings to download.)"}]
    build_transcript(messages, ".", spy)
    assert calls == []


def test_media_markers_toggle_drops_marker_but_keeps_voice(tmp_path):
    (tmp_path / "a.ogg").write_bytes(b"x")
    messages = [
        {"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
         "media_type": "voice_message", "duration_seconds": 5, "file": "a.ogg"},
        {"type": "message", "date": "2026-06-20T10:01:00", "from": "A",
         "media_type": "sticker", "sticker_emoji": ":)"},
    ]
    on, _ = build_transcript(messages, str(tmp_path), fake_transcribe, media_markers=True)
    off, stats = build_transcript(messages, str(tmp_path), fake_transcribe, media_markers=False)
    assert on[1] == "[2026-06-20 10:01] A (sticker :))"
    # markers off: the sticker line is gone, but the voice note is STILL transcribed
    assert off == ["[2026-06-20 10:00] A (voice 5s): <transcript of a.ogg>"]
    assert stats["transcribed"] == 1
    assert "media" not in stats


def test_photo_with_caption():
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "photo": "photos/p.jpg",
                 "text_entities": [{"type": "plain", "text": "look"}]}]
    lines, _ = build_transcript(messages, ".", fake_transcribe)
    assert lines == ["[2026-06-20 10:00] A (photo): look"]


def test_document_present_with_caption(tmp_path):
    (tmp_path / "files").mkdir()
    (tmp_path / "files" / "report.pdf").write_bytes(b"x")
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "file": "files/report.pdf", "file_name": "report.pdf",
                 "text_entities": [{"type": "plain", "text": "see this"}]}]
    lines, _ = build_transcript(messages, str(tmp_path), fake_transcribe)
    assert lines == ["[2026-06-20 10:00] A (file: report.pdf): see this"]


def test_document_not_exported_is_flagged():
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "file": "(File not included. Change data exporting settings to download.)",
                 "file_name": "report.pdf"}]
    lines, _ = build_transcript(messages, ".", fake_transcribe)
    assert lines == ["[2026-06-20 10:00] A (file: report.pdf [not exported])"]


def test_voice_caption_suffix(tmp_path):
    (tmp_path / "a.ogg").write_bytes(b"x")
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "media_type": "voice_message", "duration_seconds": 5, "file": "a.ogg",
                 "text_entities": [{"type": "plain", "text": "my note"}]}]
    lines, _ = build_transcript(messages, str(tmp_path), fake_transcribe)
    assert lines == ["[2026-06-20 10:00] A (voice 5s): <transcript of a.ogg> | caption: my note"]


def test_fallback_duration_and_sender(tmp_path):
    (tmp_path / "a.ogg").write_bytes(b"x")
    messages = [
        {"type": "message", "date": "2026-06-20T10:00:00",  # no 'from', no 'duration_seconds'
         "media_type": "voice_message", "file": "a.ogg"},
        {"type": "message", "date": "2026-06-20T10:01:00"},  # no content -> empty
    ]
    lines, stats = build_transcript(messages, str(tmp_path), fake_transcribe)
    assert lines == ["[2026-06-20 10:00] Unknown (voice ?s): <transcript of a.ogg>"]
    assert stats["empty"] == 1


def test_location_poll_contact_not_dropped():
    messages = [
        {"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
         "location_information": {"latitude": 1}},
        {"type": "message", "date": "2026-06-20T10:01:00", "from": "A", "poll": {"question": "q"}},
        {"type": "message", "date": "2026-06-20T10:02:00", "from": "A",
         "contact_information": {"first_name": "S"}},
    ]
    lines, stats = build_transcript(messages, ".", fake_transcribe)
    assert lines == [
        "[2026-06-20 10:00] A (location)",
        "[2026-06-20 10:01] A (poll)",
        "[2026-06-20 10:02] A (contact)",
    ]
    assert stats["media"] == 3
    assert "empty" not in stats


def test_audio_files_opt_in(tmp_path):
    (tmp_path / "song.mp3").write_bytes(b"x")
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "media_type": "audio_file", "duration_seconds": 200,
                 "performer": "Band", "title": "Song", "file": "song.mp3"}]
    default, _ = build_transcript(messages, str(tmp_path), fake_transcribe)
    assert default == ["[2026-06-20 10:00] A (audio: Band - Song)"]
    opted, stats = build_transcript(messages, str(tmp_path), fake_transcribe, audio_files=True)
    assert opted == ["[2026-06-20 10:00] A (audio 200s): <transcript of song.mp3>"]
    assert stats["transcribed"] == 1


# --- video files (regular videos, not round video notes) ------------------------------
def test_video_file_marker_by_default():
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "media_type": "video_file"}]
    lines, _ = build_transcript(messages, ".", fake_transcribe)
    assert lines == ["[2026-06-20 10:00] A (video)"]


def test_video_file_transcribed_when_enabled(tmp_path):
    (tmp_path / "v.mp4").write_bytes(b"x")
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "media_type": "video_file", "duration_seconds": 12, "file": "v.mp4"}]
    lines, stats = build_transcript(messages, str(tmp_path), fake_transcribe, video_files=True)
    assert lines == ["[2026-06-20 10:00] A (video 12s): <transcript of v.mp4>"]
    assert stats["transcribed"] == 1


def test_video_files_flag_does_not_pull_in_audio_files(tmp_path):
    """--video-files must not also transcribe audio_file (each flag is independent)."""
    (tmp_path / "song.mp3").write_bytes(b"x")
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "media_type": "audio_file", "performer": "B", "title": "S", "file": "song.mp3"}]
    lines, _ = build_transcript(messages, str(tmp_path), fake_transcribe, video_files=True)
    assert lines == ["[2026-06-20 10:00] A (audio: B - S)"]


# --- photo OCR (injected describer) ---------------------------------------------------
def test_photo_ocr_when_enabled(tmp_path):
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "p.jpg").write_bytes(b"x")
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "photo": "photos/p.jpg"}]
    lines, stats = build_transcript(
        messages, str(tmp_path), fake_transcribe, describe=fake_describe)
    assert lines == ["[2026-06-20 10:00] A (photo, text): <ocr of p.jpg>"]
    assert stats["described"] == 1


def test_photo_ocr_with_caption(tmp_path):
    (tmp_path / "p.jpg").write_bytes(b"x")
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A", "photo": "p.jpg",
                 "text_entities": [{"type": "plain", "text": "look"}]}]
    lines, _ = build_transcript(messages, str(tmp_path), fake_transcribe, describe=fake_describe)
    assert lines == ["[2026-06-20 10:00] A (photo, text): <ocr of p.jpg> | caption: look"]


def test_photo_ocr_empty_falls_back_to_marker(tmp_path):
    (tmp_path / "p.jpg").write_bytes(b"x")
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A", "photo": "p.jpg",
                 "text_entities": [{"type": "plain", "text": "hi"}]}]
    lines, stats = build_transcript(
        messages, str(tmp_path), fake_transcribe, describe=lambda p: "   ")
    assert lines == ["[2026-06-20 10:00] A (photo): hi"]
    assert stats["media"] == 1 and "described" not in stats


def test_photo_ocr_missing_file_not_called():
    calls = []

    def spy(path):
        calls.append(path)
        return "text"

    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "photo": "(File not included. Change data exporting settings to download.)"}]
    lines, _ = build_transcript(messages, ".", fake_transcribe, describe=spy)
    assert calls == []
    assert lines == ["[2026-06-20 10:00] A (photo)"]


def test_photo_unchanged_without_describer():
    """With no describer, photos stay plain markers (default behaviour, backward compatible)."""
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A", "photo": "p.jpg",
                 "text_entities": [{"type": "plain", "text": "hi"}]}]
    lines, _ = build_transcript(messages, ".", fake_transcribe)
    assert lines == ["[2026-06-20 10:00] A (photo): hi"]


# --- HQ media describe: stickers + animations (the --describe-hq path) ----------------
def test_media_describe_sticker(tmp_path):
    (tmp_path / "stickers").mkdir()
    (tmp_path / "stickers" / "s.webp").write_bytes(b"x")
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "media_type": "sticker", "sticker_emoji": ":)", "file": "stickers/s.webp"}]
    lines, stats = build_transcript(
        messages, str(tmp_path), fake_transcribe,
        media_describe=fake_describe, describe_media=frozenset({"sticker"}))
    assert lines == ["[2026-06-20 10:00] A (sticker :), described): <ocr of s.webp>"]
    assert stats["described"] == 1


def test_media_describe_animation(tmp_path):
    (tmp_path / "video_files").mkdir()
    (tmp_path / "video_files" / "g.mp4").write_bytes(b"x")
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "media_type": "animation", "file": "video_files/g.mp4"}]
    lines, _ = build_transcript(
        messages, str(tmp_path), fake_transcribe,
        media_describe=fake_describe, describe_media=frozenset({"animation"}))
    assert lines == ["[2026-06-20 10:00] A (animation, described): <ocr of g.mp4>"]


def test_media_describe_off_by_default():
    """Without describe_media, stickers/animations stay plain markers (default behaviour)."""
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "media_type": "sticker", "sticker_emoji": ":)"}]
    lines, _ = build_transcript(messages, ".", fake_transcribe, media_describe=fake_describe)
    assert lines == ["[2026-06-20 10:00] A (sticker :))"]


def test_media_describe_missing_file_not_called():
    calls = []

    def spy(path):
        calls.append(path)
        return "x"

    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
                 "media_type": "animation",
                 "file": "(File not included. Change data exporting settings to download.)"}]
    lines, _ = build_transcript(messages, ".", fake_transcribe,
                                media_describe=spy, describe_media=frozenset({"animation"}))
    assert calls == []
    assert lines == ["[2026-06-20 10:00] A (animation [not exported])"]


# --- _photo_reader: composing scene-describe (--describe) with OCR (--ocr) -------------
def test_photo_reader_describe_only():
    fn, label = _photo_reader(lambda p: "a cat on a sofa", None)
    assert label == "described"
    assert fn("x.jpg") == "a cat on a sofa"


def test_photo_reader_ocr_only():
    fn, label = _photo_reader(None, lambda p: "INVOICE 42")
    assert label == "text"
    assert fn("x.jpg") == "INVOICE 42"


def test_photo_reader_both_merges():
    fn, label = _photo_reader(lambda p: "a receipt", lambda p: "Total 9.99")
    assert label == "described"
    assert fn("x.jpg") == "a receipt | text: Total 9.99"


def test_photo_reader_both_with_one_side_empty():
    only_text, _ = _photo_reader(lambda p: "   ", lambda p: "Total 9.99")
    assert only_text("x.jpg") == "text: Total 9.99"
    only_caption, _ = _photo_reader(lambda p: "a receipt", lambda p: "   ")
    assert only_caption("x.jpg") == "a receipt"


def test_photo_reader_neither():
    fn, label = _photo_reader(None, None)
    assert fn is None and label == "text"


def test_build_transcript_describe_plus_ocr(tmp_path):
    (tmp_path / "p.jpg").write_bytes(b"x")
    describe, label = _photo_reader(lambda p: "a whiteboard", lambda p: "Sprint")
    messages = [{"type": "message", "date": "2026-06-20T10:00:00", "from": "A", "photo": "p.jpg"}]
    lines, stats = build_transcript(
        messages, str(tmp_path), fake_transcribe, describe=describe, photo_label=label)
    assert lines == ["[2026-06-20 10:00] A (photo, described): a whiteboard | text: Sprint"]
    assert stats["described"] == 1


# --- find_json ------------------------------------------------------------------------
def test_find_json_prefers_exact_result(tmp_path):
    (tmp_path / "result_v2.json").write_text("{}")
    (tmp_path / "result.json").write_text("{}")
    assert os.path.basename(find_json(str(tmp_path))) == "result.json"


def test_find_json_substring_when_no_exact(tmp_path):
    (tmp_path / "chat_result_1.json").write_text("{}")
    (tmp_path / "zzz.json").write_text("{}")
    assert os.path.basename(find_json(str(tmp_path))) == "chat_result_1.json"


def test_find_json_sorted_first_when_no_result(tmp_path):
    (tmp_path / "b.json").write_text("{}")
    (tmp_path / "a.json").write_text("{}")
    assert os.path.basename(find_json(str(tmp_path))) == "a.json"


def test_find_json_single(tmp_path):
    (tmp_path / "export_anything.json").write_text("{}")
    assert os.path.basename(find_json(str(tmp_path))) == "export_anything.json"


def test_find_json_none_exits(tmp_path):
    with pytest.raises(SystemExit):
        find_json(str(tmp_path))


# --- end-to-end over the committed synthetic fixture ----------------------------------
def test_sample_fixture_lossless_mapping():
    with open(os.path.join(FIXTURE, "result.json"), encoding="utf-8") as fh:
        data = json.load(fh)
    lines, stats = build_transcript(
        data["messages"], FIXTURE, lambda p: "[dry-run - not transcribed]"
    )
    assert lines == EXPECTED_FIXTURE_LINES
    # Every content-bearing message is represented; only the service + 1 empty are skipped.
    assert dict(stats) == {"text": 2, "missing": 2, "media": 9, "service": 1, "empty": 1}


# --- CLI: main() end-to-end -----------------------------------------------------------
def test_main_dry_run_writes_file(tmp_path):
    out = tmp_path / "merged.md"
    rc = main(["--dry-run", FIXTURE, "--out", str(out)])
    assert rc == 0
    assert out.read_text(encoding="utf-8") == "\n".join(EXPECTED_FIXTURE_LINES) + "\n"


def test_main_missing_dir_exits(tmp_path):
    with pytest.raises(SystemExit):
        main(["--dry-run", str(tmp_path / "does_not_exist")])


def test_main_describes_photos_by_default(tmp_path):
    """Photo captioning is on by default; --no-describe turns it off (dry-run uses a stub)."""
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "p.jpg").write_bytes(b"x")
    (tmp_path / "result.json").write_text(json.dumps({"messages": [
        {"type": "message", "date": "2026-06-20T10:00:00", "from": "A", "photo": "photos/p.jpg"}]}))
    out = tmp_path / "m.md"

    main(["--dry-run", str(tmp_path), "--out", str(out)])
    assert out.read_text(encoding="utf-8").strip() == (
        "[2026-06-20 10:00] A (photo, described): [dry-run - not described]")

    main(["--dry-run", "--no-describe", str(tmp_path), "--out", str(out)])
    assert out.read_text(encoding="utf-8").strip() == "[2026-06-20 10:00] A (photo)"


def test_main_auto_uses_hq_when_available(tmp_path, monkeypatch):
    """By default (no flag), the HQ describer + sticker/GIF captions are used iff [describe-hq] is
    installed; otherwise stickers/GIFs stay plain markers."""
    (tmp_path / "stickers").mkdir()
    (tmp_path / "stickers" / "s.webp").write_bytes(b"x")
    (tmp_path / "result.json").write_text(json.dumps({"messages": [
        {"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
         "media_type": "sticker", "sticker_emoji": ":)", "file": "stickers/s.webp"}]}))
    out = tmp_path / "m.md"

    monkeypatch.setattr(whispergram, "_hq_available", lambda: True)
    main(["--dry-run", str(tmp_path), "--out", str(out)])
    assert out.read_text(encoding="utf-8").strip() == (
        "[2026-06-20 10:00] A (sticker :), described): [dry-run - not described]")

    monkeypatch.setattr(whispergram, "_hq_available", lambda: False)
    main(["--dry-run", str(tmp_path), "--out", str(out)])
    assert out.read_text(encoding="utf-8").strip() == "[2026-06-20 10:00] A (sticker :))"


def test_configure_hf_env(monkeypatch):
    """Telemetry is disabled by default; --offline forces cache-only, zero-network env vars."""
    from whispergram import _configure_hf_env
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.delenv(var, raising=False)

    _configure_hf_env(offline=False)
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert "HF_HUB_OFFLINE" not in os.environ

    _configure_hf_env(offline=True)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


# --- metadata -------------------------------------------------------------------------
# --- resume cache + progress total + queue (v0.7.0) -----------------------------------
def test_cache_persists_and_reloads(tmp_path):
    p = str(tmp_path / ".whispergram_cache.json")
    _Cache(p).put("k1", "hello")          # write + flush
    c = _Cache(p)
    c.put("k2", "world")
    fresh = _Cache(p)                     # a later run reads what was flushed -> resume
    assert fresh.get("k1") == "hello"
    assert fresh.get("k2") == "world"
    assert fresh.get("missing") is None


def test_cache_none_path_is_memory_only():
    c = _Cache(None)
    c.put("k", "v")
    assert c.get("k") == "v"  # works in-memory; nothing persisted


def test_with_cache_skips_recompute(tmp_path):
    calls = []

    def fn(path):
        calls.append(path)
        return f"<{os.path.basename(path)}>"

    a = str(tmp_path / "a.ogg")
    (tmp_path / "a.ogg").write_bytes(b"x")
    cpath = str(tmp_path / "c.json")
    wrapped = _with_cache(fn, _Cache(cpath), "whisper:large-v3:None", str(tmp_path))
    assert wrapped(a) == "<a.ogg>"
    assert wrapped(a) == "<a.ogg>"
    assert calls == [a]  # computed once; second call served from cache

    calls.clear()  # a NEW run with a reloaded cache also skips recompute (resume)
    wrapped2 = _with_cache(fn, _Cache(cpath), "whisper:large-v3:None", str(tmp_path))
    assert wrapped2(a) == "<a.ogg>"
    assert calls == []


def test_with_cache_none_disables():
    def fn(_p):
        return "x"
    assert _with_cache(fn, None, "eng", ".") is fn  # no cache -> passthrough


def test_with_cache_skips_empty_results(tmp_path):
    """A failed/disabled describer returns '' - that must NOT be cached, or a later run with a
    working model would forever read the empty hit and never re-caption the file."""
    state = {"working": False}

    def fn(_path):
        return "a real caption" if state["working"] else ""

    img = str(tmp_path / "p.jpg")
    (tmp_path / "p.jpg").write_bytes(b"x")
    cpath = str(tmp_path / "c.json")
    w1 = _with_cache(fn, _Cache(cpath), "photo:eng", str(tmp_path))
    assert w1(img) == ""  # model disabled this run; nothing persisted

    state["working"] = True  # next run, model works -> must recompute, not serve the empty ""
    w2 = _with_cache(fn, _Cache(cpath), "photo:eng", str(tmp_path))
    assert w2(img) == "a real caption"


def test_cache_key_distinguishes_subfolders(tmp_path):
    """Same basename + same size in different Telegram subfolders must not collide."""
    for sub in ("voice_messages", "round_video_messages"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "a.ogg").write_bytes(b"1234")  # identical name and size
    k1 = _cache_key("whisper:x", str(tmp_path / "voice_messages" / "a.ogg"), str(tmp_path))
    k2 = _cache_key("whisper:x", str(tmp_path / "round_video_messages" / "a.ogg"), str(tmp_path))
    assert k1 != k2


def test_count_jobs_matches_on_job(tmp_path):
    (tmp_path / "voice_messages").mkdir()
    (tmp_path / "voice_messages" / "a.ogg").write_bytes(b"x")
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "p.jpg").write_bytes(b"x")
    messages = [
        {"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
         "media_type": "voice_message", "file": "voice_messages/a.ogg"},
        {"type": "message", "date": "2026-06-20T10:01:00", "from": "A", "photo": "photos/p.jpg"},
        {"type": "message", "date": "2026-06-20T10:02:00", "from": "A",
         "text_entities": [{"type": "plain", "text": "hi"}]},
        {"type": "message", "date": "2026-06-20T10:03:00", "from": "A",
         "media_type": "voice_message",
         "file": "(File not included. Change data exporting settings to download.)"},
    ]
    total = count_jobs(messages, str(tmp_path), describe_photos=True)
    calls = []
    build_transcript(messages, str(tmp_path), fake_transcribe, describe=fake_describe,
                     on_job=lambda label: calls.append(label))
    assert total == len(calls) == 2  # present voice + photo; missing voice + text excluded


def test_safe_name():
    out = _safe_name('Anastasia / Tinder: <work>')
    assert not any(c in out for c in '<>:"/\\|?*')
    assert _safe_name("") == "chat"
    assert _safe_name(None) == "chat"


def test_main_queue_two_folders(tmp_path):
    for sub, name in (("a", "Alice"), ("b", "Bob")):
        d = tmp_path / sub
        d.mkdir()
        (d / "result.json").write_text(json.dumps({"name": name, "messages": [
            {"type": "message", "date": "2026-06-20T10:00:00", "from": "X",
             "text_entities": [{"type": "plain", "text": "hi"}]}]}))
    out_dir = tmp_path / "merged"
    main(["--dry-run", "--no-describe", str(tmp_path / "a"), str(tmp_path / "b"),
          "--out-dir", str(out_dir)])
    for name in ("Alice", "Bob"):
        preview = (out_dir / f"{name}.dry-run.md").read_text(encoding="utf-8")
        assert preview.strip() == "[2026-06-20 10:00] X: hi"


def _write_export(folder, chat_name, text):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps({"name": chat_name, "messages": [
        {"type": "message", "date": "2026-06-20T10:00:00", "from": "X",
         "text_entities": [{"type": "plain", "text": text}]}]}))


def test_dedupe_output_avoids_overwrite(tmp_path):
    used = set()
    a = str(tmp_path / "Work.md")
    b = str(tmp_path / "Work.md")
    assert _dedupe_output(a, used) == a              # first claim keeps the name
    assert _dedupe_output(b, used) == str(tmp_path / "Work (2).md")  # second is disambiguated
    assert _dedupe_output(b, used) == str(tmp_path / "Work (3).md")  # and again


def test_main_out_dir_same_chat_name_no_data_loss(tmp_path):
    """Two folders whose chats share a name must NOT clobber each other in --out-dir."""
    _write_export(tmp_path / "a", "Work", "from A")
    _write_export(tmp_path / "b", "Work", "from B")
    out_dir = tmp_path / "merged"
    rc = main(["--dry-run", "--no-describe", str(tmp_path / "a"), str(tmp_path / "b"),
               "--out-dir", str(out_dir)])
    assert rc == 0
    assert "from A" in (out_dir / "Work.dry-run.md").read_text(encoding="utf-8")
    assert "from B" in (out_dir / "Work (2).dry-run.md").read_text(encoding="utf-8")


def test_main_queue_continues_after_bad_folder(tmp_path):
    """A corrupt export must not abort the queue; good folders still run, exit code is non-zero."""
    _write_export(tmp_path / "good1", "G1", "one")
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "result.json").write_text("{ this is not valid json ")
    _write_export(tmp_path / "good2", "G2", "two")
    out_dir = tmp_path / "merged"
    rc = main(["--dry-run", "--no-describe",
               str(tmp_path / "good1"), str(tmp_path / "bad"), str(tmp_path / "good2"),
               "--out-dir", str(out_dir)])
    assert rc == 1  # the bad folder is reported as a failure
    # the folder before the bad one AND the one after it
    assert "one" in (out_dir / "G1.dry-run.md").read_text(encoding="utf-8")
    assert "two" in (out_dir / "G2.dry-run.md").read_text(encoding="utf-8")


def test_out_and_out_dir_mutually_exclusive(tmp_path):
    _write_export(tmp_path / "a", "A", "hi")
    with pytest.raises(SystemExit):
        main(["--dry-run", "--no-describe", str(tmp_path / "a"),
              "--out", str(tmp_path / "x.md"), "--out-dir", str(tmp_path / "out")])


# --- round-trip: rich export -> full pipeline -> exact diff -> prove resume ------------
# The transcriber/describer can't run offline, so they are injected as deterministic, call-
# counting fakes. Everything else (cache, queue, progress, output, every media branch) is the
# real code path. This is the "only a verified round-trip counts" check: build a chat that uses
# every documented media type, run whispergram for real, and diff the merged file line-for-line.
_RICH_MESSAGES = [
    {"date": "2026-06-20T12:00:00", "from": "Alex", "text": "hello"},
    {"date": "2026-06-20T12:01:00", "from": "Alex", "media_type": "voice_message",
     "file": "voice_messages/v1.ogg", "duration_seconds": 6},
    {"date": "2026-06-20T12:02:00", "from": "You", "media_type": "video_message",
     "file": "round_video_messages/r1.mp4", "duration_seconds": 8},
    {"date": "2026-06-20T12:03:00", "from": "Alex", "media_type": "audio_file",
     "file": "files/song.mp3", "duration_seconds": 200},
    {"date": "2026-06-20T12:04:00", "from": "You", "media_type": "video_file",
     "file": "video_files/clip.mp4", "duration_seconds": 12},
    {"date": "2026-06-20T12:05:00", "from": "Alex", "photo": "photos/p.jpg", "text": "whiteboard"},
    {"date": "2026-06-20T12:06:00", "from": "You", "media_type": "sticker",
     "file": "stickers/s.webp"},
    {"date": "2026-06-20T12:07:00", "from": "Alex", "media_type": "animation",
     "file": "files/g.mp4"},
    {"date": "2026-06-20T12:08:00", "from": "You", "media_type": "voice_message",
     "file": "(File not included. Change data exporting settings to download.)",
     "duration_seconds": 3},
    {"date": "2026-06-20T12:09:00", "from": "Alex", "text": "bye"},
]

_RICH_EXPECTED = [
    "[2026-06-20 12:00] Alex: hello",
    "[2026-06-20 12:01] Alex (voice 6s): <t:v1.ogg>",
    "[2026-06-20 12:02] You (video-note 8s): <t:r1.mp4>",
    "[2026-06-20 12:03] Alex (audio 200s): <t:song.mp3>",
    "[2026-06-20 12:04] You (video 12s): <t:clip.mp4>",
    "[2026-06-20 12:05] Alex (photo, described): <d:p.jpg> | caption: whiteboard",
    "[2026-06-20 12:06] You (sticker, described): <d:s.webp>",
    "[2026-06-20 12:07] Alex (animation, described): <d:g.mp4>",
    "[2026-06-20 12:08] You (voice 3s): [not exported]",
    "[2026-06-20 12:09] Alex: bye",
]


def _build_rich_export(folder):
    """Write the rich export + every referenced media file so is_missing_media() sees them."""
    folder.mkdir(parents=True, exist_ok=True)
    for msg in _RICH_MESSAGES:
        ref = msg.get("file") or msg.get("photo") or ""
        if ref and "(" not in ref:  # skip the not-exported placeholder
            f = folder / ref
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"media-bytes")
    messages = [
        {"type": "message", **m,
         **({"text_entities": [{"type": "plain", "text": m["text"]}]} if "text" in m else {})}
        for m in _RICH_MESSAGES
    ]
    for m in messages:
        m.pop("text", None)
    (folder / "result.json").write_text(
        json.dumps({"name": "Rich Chat", "messages": messages}), encoding="utf-8")


def _inject_fake_models(monkeypatch, t_calls, d_calls):
    """Replace the heavy factories with deterministic, call-recording fakes (HQ path: the
    describer also captions stickers/GIFs, so all three model-call sites are exercised)."""
    def fake_t(path):
        t_calls.append(os.path.basename(path))
        return f"<t:{os.path.basename(path)}>"

    def fake_d(path):
        d_calls.append(os.path.basename(path))
        return f"<d:{os.path.basename(path)}>"

    monkeypatch.setattr(whispergram, "load_model", lambda *a, **k: object())
    monkeypatch.setattr(whispergram, "make_transcriber", lambda *a, **k: fake_t)
    monkeypatch.setattr(whispergram, "_hq_available", lambda: True)
    monkeypatch.setattr(whispergram, "make_hq_describer", lambda *a, **k: fake_d)


def test_round_trip_every_media_type(tmp_path, monkeypatch):
    export = tmp_path / "ChatExport"
    _build_rich_export(export)
    out = tmp_path / "merged.md"
    t_calls, d_calls = [], []
    _inject_fake_models(monkeypatch, t_calls, d_calls)

    rc = main(["--audio-files", "--video-files", str(export), "--out", str(out)])

    assert rc == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines == _RICH_EXPECTED                       # exact line-for-line fidelity
    assert t_calls == ["v1.ogg", "r1.mp4", "song.mp3", "clip.mp4"]  # 4 present, missing skipped
    assert d_calls == ["p.jpg", "s.webp", "g.mp4"]       # photo + sticker + animation


def test_round_trip_resume_recomputes_nothing(tmp_path, monkeypatch):
    """Second run over the same export must serve every item from the on-disk cache."""
    export = tmp_path / "ChatExport"
    _build_rich_export(export)
    out = tmp_path / "merged.md"

    t1, d1 = [], []
    _inject_fake_models(monkeypatch, t1, d1)
    main(["--audio-files", "--video-files", str(export), "--out", str(out)])
    assert (t1, d1) != ([], [])                          # first run did the work
    assert (export / ".whispergram_cache.json").exists()

    t2, d2 = [], []                                      # a fresh run, fresh call recorders
    _inject_fake_models(monkeypatch, t2, d2)
    main(["--audio-files", "--video-files", str(export), "--out", str(out)])
    assert t2 == [] and d2 == []                         # resume: nothing recomputed
    assert out.read_text(encoding="utf-8").splitlines() == _RICH_EXPECTED  # identical output


# --- batched inference + BOM tolerance (v0.8.0) ---------------------------------------
class _FakeSeg:
    def __init__(self, text):
        self.text = text


class _FakeModel:
    """Stand-in for a loaded WhisperModel: records calls, returns fixed segments."""
    def __init__(self):
        self.calls = []

    def transcribe(self, path, language=None, vad_filter=True, **kw):
        self.calls.append({"path": path, "batch_size": kw.get("batch_size")})
        return [_FakeSeg(" hello "), _FakeSeg("world ")], None


def test_make_transcriber_sequential_default():
    """batch_size 0 uses the plain model.transcribe path (no faster-whisper import needed)."""
    m = _FakeModel()
    transcribe = make_transcriber(m, None)            # default batch_size=0
    assert transcribe("a.ogg") == "hello world"
    assert transcribe("a.ogg") == "hello world"       # cached, model called once
    assert len(m.calls) == 1
    assert m.calls[0]["batch_size"] is None           # plain model gets no batch_size kwarg


def test_make_transcriber_empty_is_no_speech():
    class Silent(_FakeModel):
        def transcribe(self, path, language=None, vad_filter=True, **kw):
            return [], None
    assert make_transcriber(Silent(), None)("x.ogg") == "[no speech]"


def test_make_transcriber_one_bad_file_does_not_abort():
    """A file that makes the model raise (e.g. a video with no audio) must degrade to a marker,
    not propagate and kill the whole folder's queue."""
    class Boom(_FakeModel):
        def transcribe(self, path, language=None, vad_filter=True, **kw):
            raise IndexError("tuple index out of range")
    assert make_transcriber(Boom(), None)("video_13.mp4") == "[transcription failed]"


def test_sample_indices_handles_single_frame():
    # the .webm 1-frame case that used to divide by zero
    assert whispergram._sample_indices(1, 6) == [0]
    assert whispergram._sample_indices(0, 6) == [0]      # empty guard, no crash
    assert whispergram._sample_indices(5, 1) == [2]      # max_frames<=1 -> middle frame
    idxs = whispergram._sample_indices(10, 6)            # normal: 6 in-order, in-range indices
    assert idxs == sorted(idxs) and len(idxs) == 6 and idxs[0] == 0 and idxs[-1] == 9
    assert all(0 <= i < 10 for i in idxs)


def test_batch_size_flag_parses():
    assert _parse_args(["."]).batch_size == 0               # default off
    assert _parse_args(["--batch-size", "16", "."]).batch_size == 16


def test_main_tolerates_utf8_bom_json(tmp_path):
    """Some exports/edited JSON carry a UTF-8 BOM; it must not crash the run."""
    d = tmp_path / "exp"
    d.mkdir()
    payload = {"name": "BOM", "messages": [
        {"type": "message", "date": "2026-06-20T10:00:00", "from": "X",
         "text_entities": [{"type": "plain", "text": "hi"}]}]}
    (d / "result.json").write_text(json.dumps(payload), encoding="utf-8-sig")  # writes a BOM
    out = tmp_path / "merged.md"
    rc = main(["--dry-run", "--no-describe", str(d), "--out", str(out)])
    assert rc == 0
    assert out.read_text(encoding="utf-8").strip() == "[2026-06-20 10:00] X: hi"


def test_tgs_sticker_left_as_marker(tmp_path):
    """.tgs (Lottie animated stickers) can't be opened by a vision model: skip the describe
    attempt, render a plain marker, and don't count it as a job (keeps the bar total honest)."""
    (tmp_path / "stickers").mkdir()
    (tmp_path / "stickers" / "a.tgs").write_bytes(b"x")    # present but undescribable
    (tmp_path / "stickers" / "b.webp").write_bytes(b"x")   # present + describable
    messages = [
        {"type": "message", "date": "2026-06-20T10:00:00", "from": "A",
         "media_type": "sticker", "file": "stickers/a.tgs"},
        {"type": "message", "date": "2026-06-20T10:01:00", "from": "A",
         "media_type": "sticker", "file": "stickers/b.webp"},
    ]
    dm = frozenset({"sticker", "animation"})
    total = count_jobs(messages, str(tmp_path), describe_media=dm)
    calls = []
    lines, _ = build_transcript(messages, str(tmp_path), fake_transcribe,
                                media_describe=fake_describe, describe_media=dm,
                                on_job=lambda label: calls.append(label))
    assert total == len(calls) == 1                        # only the .webp is a describe job
    assert calls == ["b.webp"]
    assert "[2026-06-20 10:00] A (sticker)" in lines       # .tgs -> plain marker, not described
    assert any("(sticker, described): <ocr of b.webp>" in ln for ln in lines)


def test_is_describable():
    assert whispergram._is_describable("x/AnimatedSticker.tgs") is False
    assert whispergram._is_describable("x/photo.JPG") is True
    assert whispergram._is_describable("x/sticker.webp") is True


def test_find_tesseract(monkeypatch):
    from whispergram import _find_tesseract
    # already on PATH -> None (pytesseract's default discovery is fine)
    monkeypatch.setattr(whispergram.shutil, "which", lambda _n: "C:/x/tesseract.exe")
    assert _find_tesseract() is None
    # not on PATH but present at the standard install location -> return that path
    monkeypatch.setattr(whispergram.shutil, "which", lambda _n: None)
    std = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    monkeypatch.setattr(whispergram.os.path, "isfile", lambda p: p == std)
    assert _find_tesseract() == std
    # not on PATH and nowhere standard -> None
    monkeypatch.setattr(whispergram.os.path, "isfile", lambda _p: False)
    assert _find_tesseract() is None


def test_prevent_sleep_returns_callable():
    """Off Windows it's a no-op; either way it returns a callable restore fn that doesn't raise."""
    restore = whispergram._prevent_sleep()
    assert callable(restore)
    restore()  # must not raise


# --- Instagram reader (v0.9.0) ---------------------------------------------------------
def _moji(s):
    """Simulate Instagram's latin-1-escaped-UTF-8 mangling of a string."""
    return s.encode("utf-8").decode("latin-1")


def test_fix_mojibake_roundtrip():
    assert _fix_mojibake(_moji("привіт 💋")) == "привіт 💋"   # mojibaked -> repaired
    assert _fix_mojibake("plain ascii") == "plain ascii"      # ascii unchanged
    assert _fix_mojibake("вже коректний") == "вже коректний"  # already-correct Cyrillic unchanged
    assert _fix_mojibake("") == ""


def test_ig_media_path():
    full = "your_instagram_activity/messages/inbox/x/audio/clip.mp4"
    assert _ig_media_path(full) == "audio/clip.mp4"           # last two components
    assert _ig_media_path("photos/p.jpg") == "photos/p.jpg"
    assert _ig_media_path("") == ""


def _write_ig_thread(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "audio").mkdir()
    (folder / "audio" / "v.mp4").write_bytes(b"x")
    (folder / "photos").mkdir()
    (folder / "photos" / "p.jpg").write_bytes(b"x")
    pre = "your_instagram_activity/messages/inbox/maria/"
    data = {
        "participants": [{"name": "Maria"}, {"name": "David"}],
        "title": _moji("Марічка"),
        "messages": [  # deliberately newest-first / out of order
            {"sender_name": "David", "timestamp_ms": 3000, "content": _moji("привіт")},
            {"sender_name": _moji("Марічка"), "timestamp_ms": 1000,
             "audio_files": [{"uri": pre + "audio/v.mp4"}]},
            {"sender_name": "David", "timestamp_ms": 2000,
             "share": {"link": "https://www.instagram.com/reel/ABC/",
                       "original_content_owner": "someone", "share_text": _moji("кіно")}},
            {"sender_name": _moji("Марічка"), "timestamp_ms": 1500,
             "photos": [{"uri": pre + "photos/p.jpg"}], "content": _moji("дивись")},
            {"sender_name": "David", "timestamp_ms": 2500,
             "reactions": [{"actor": "Maria", "reaction": "love"}]},  # reaction-only -> no line
        ],
    }
    (folder / "message_1.json").write_text(json.dumps(data), encoding="utf-8")


def test_is_instagram_export(tmp_path):
    ig = tmp_path / "ig"
    _write_ig_thread(ig)
    assert is_instagram_export(str(ig)) is True
    assert is_instagram_export(FIXTURE) is False             # the Telegram fixture
    assert is_instagram_export(str(tmp_path / "nope")) is False


def test_normalize_instagram(tmp_path):
    ig = tmp_path / "ig"
    _write_ig_thread(ig)
    msgs, name = _normalize_instagram(str(ig))
    assert name == "Марічка"                                 # title decoded
    assert [m["date"] for m in msgs] == sorted(m["date"] for m in msgs)  # chronological
    voice = [m for m in msgs if m.get("media_type") == "voice_message"]
    photo = [m for m in msgs if m.get("photo")]
    share = [m for m in msgs if "[shared reel/post" in (m.get("text") or "")]
    assert voice and voice[0]["file"] == "audio/v.mp4"       # path = last 2 components
    assert photo and photo[0]["photo"] == "photos/p.jpg"
    assert share and "instagram.com/reel/ABC" in share[0]["text"] and "someone" in share[0]["text"]
    assert any(m.get("from") == "Марічка" for m in msgs)     # sender decoded
    assert any((m.get("text") or "") == "привіт" for m in msgs)  # content decoded
    assert not any((m.get("text") or "") == "love" for m in msgs)  # reaction-only dropped


def test_main_instagram_end_to_end(tmp_path):
    ig = tmp_path / "ChatExport_ig"
    _write_ig_thread(ig)
    out = tmp_path / "merged.md"
    rc = main(["--dry-run", "--no-describe", str(ig), "--out", str(out)])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert "привіт" in text and "дивись" in text             # decoded content
    assert "instagram.com/reel/ABC" in text                  # shared reel rendered inline
    assert "Ð" not in text and "Ñ" not in text               # no mojibake leaked through


# --- interactive menu (v0.10.0) -------------------------------------------------------
def test_parse_selection():
    assert _parse_selection("all", 5) == [1, 2, 3, 4, 5]
    assert _parse_selection("", 3) == [1, 2, 3]
    assert _parse_selection("1,3-5", 6) == [1, 3, 4, 5]
    assert _parse_selection("2 , 4", 4) == [2, 4]
    assert _parse_selection("9", 3) == []            # out-of-range dropped
    assert _parse_selection("nonsense", 3) == []
    assert _parse_selection("1 3", 20) == [1, 3]     # not chat 13
    assert _parse_selection("1, 3 - 5 7", 20) == [1, 3, 4, 5, 7]


@pytest.mark.parametrize("text", ["\u00b2", "1\u00b2", "1-\u00b2", "\u2460"])
def test_parse_selection_survives_digits_that_are_no_numbers(text):
    """The superscript two has a key of its own next to the 1 on French keyboards. It ended the
    picker with a traceback, because str.isdigit accepts what int() does not."""
    assert _parse_selection(text, 20) == []


def _write_tg_chat(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps({"name": name, "messages": [
        {"type": "message", "date": "2026-06-20T10:00:00", "from": name,
         "media_type": "voice_message", "file": "voice_messages/a.ogg"}]}))


def test_discover_chats(tmp_path):
    _write_tg_chat(tmp_path / "tg", "Alex")
    _write_ig_thread(tmp_path / "inbox" / "maria_1")
    chats = _discover_chats(str(tmp_path))
    assert len(chats) == 2
    assert {c["platform"] for c in chats} == {"Telegram", "Instagram"}
    assert any(c["name"] == "Марічка" for c in chats)        # IG title decoded
    assert any(c["name"] == "Alex" and c["voice"] == 1 for c in chats)


def test_run_menu_everything_preset(tmp_path, monkeypatch):
    monkeypatch.setattr(whispergram, "_ocr_available", lambda: True)  # a full install
    _write_tg_chat(tmp_path / "tg", "Alex")
    _write_ig_thread(tmp_path / "inbox" / "maria_1")
    # answers: selection, preset, ocr-langs, output dir, press-enter-to-start
    answers = iter(["all", "1", "ukr+rus+eng", str(tmp_path / "out"), ""])
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))
    ns = _parse_args(["--menu", str(tmp_path)])
    dirs, ns = run_menu(ns)
    assert len(dirs) == 2
    assert ns.no_describe is False and ns.describe_hq and ns.video_files and ns.ocr
    assert ns.ocr_lang == "ukr+rus+eng"
    assert os.path.abspath(ns.out_dir) == os.path.abspath(str(tmp_path / "out"))


def test_run_menu_voice_only_and_subset(tmp_path, monkeypatch):
    _write_tg_chat(tmp_path / "a", "A")
    _write_tg_chat(tmp_path / "b", "B")
    answers = iter(["1", "2", "", ""])  # chat 1, preset 2 (voice+video), default out, go
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))
    ns = _parse_args(["--menu", str(tmp_path)])
    dirs, ns = run_menu(ns)
    assert len(dirs) == 1                              # only one chat selected
    assert ns.no_describe is True and ns.video_files is True and ns.ocr is False


class _FakeStdin:
    """Minimal stand-in so tests can control whether main() thinks it has an interactive TTY."""

    def __init__(self, tty):
        self._tty = tty

    def isatty(self):
        return self._tty


@pytest.fixture(autouse=True)
def _output_is_a_terminal(monkeypatch):
    """pytest captures stdout, so it is never a TTY here. Pretend it is one, so that _FakeStdin
    alone decides whether main() sees a terminal; the redirect tests switch it off again."""
    monkeypatch.setattr(whispergram, "_stdout_isatty", lambda: True)


def test_has_export_json(tmp_path):
    _write_tg_chat(tmp_path / "tg", "Alex")
    _write_ig_thread(tmp_path / "inbox" / "maria")
    assert _has_export_json(str(tmp_path / "tg")) is True          # Telegram export folder itself
    assert _has_export_json(str(tmp_path / "inbox" / "maria")) is True  # Instagram thread folder
    assert _has_export_json(str(tmp_path)) is False                # parent: no JSON directly inside
    stray = tmp_path / "stray"
    stray.mkdir()
    (stray / "config.json").write_text(json.dumps({"setting": 1}))  # a non-export JSON ...
    assert _has_export_json(str(stray)) is False                    # ... doesn't count as an export


def test_main_auto_menu_when_folder_has_only_nested_exports(tmp_path, monkeypatch):
    """A bare run in a parent folder (no export JSON directly inside, e.g. an Instagram
    `your_instagram_activity` root) auto-opens the picker instead of dead-ending."""
    _write_tg_chat(tmp_path / "tg", "Alex")
    _write_ig_thread(tmp_path / "inbox" / "maria")
    out = tmp_path / "out"
    # run_menu answers: selection, preset (2 = voice/video only), output dir, press-enter-to-start
    answers = iter(["all", "2", str(out), ""])
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(True))

    rc = main(["--dry-run", str(tmp_path)])          # no --menu flag; detection kicks in
    assert rc == 0
    assert len(list(out.glob("*.md"))) == 2          # both nested chats were transcribed


def test_main_auto_menu_ignores_stray_json_in_parent(tmp_path, monkeypatch):
    """A non-export *.json in the parent (e.g. config.json) must NOT suppress auto-discovery."""
    (tmp_path / "notes.json").write_text(json.dumps({"hello": "world"}))
    _write_tg_chat(tmp_path / "tg", "Alex")
    out = tmp_path / "out"
    answers = iter(["all", "2", str(out), ""])
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(True))
    rc = main(["--dry-run", str(tmp_path)])
    assert rc == 0
    assert len(list(out.glob("*.md"))) == 1          # the nested chat was still found + transcribed


def test_main_does_not_auto_menu_for_multiple_dirs(tmp_path, monkeypatch):
    """Passing several folders is an explicit queue - never hijacked into the picker, even if none
    are exports (they just skip as before)."""
    def _boom(*_a, **_k):
        raise AssertionError("discovery must not run for a multi-folder queue")

    monkeypatch.setattr(whispergram, "_discover_chats", _boom)
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(True))
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    rc = main(["--dry-run", str(a), str(b), "--out-dir", str(tmp_path / "o")])
    assert rc == 0          # both skip (no export), queue completes; discovery never fires


def test_main_bare_interactive_opens_menu_for_single_export(tmp_path, monkeypatch):
    """A bare run in a terminal opens the picker even for a single export folder (menu default)."""
    _write_tg_chat(tmp_path / "chat", "Alex")
    out = tmp_path / "out"
    answers = iter(["all", "2", str(out), ""])            # select all, preset 2, out dir, go
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(True))
    monkeypatch.setattr(whispergram, "load_model", lambda *a, **k: object())
    monkeypatch.setattr(whispergram, "make_transcriber", lambda *a, **k: (lambda p: "[x]"))
    rc = main([str(tmp_path / "chat")])                   # BARE, no flags -> menu opens
    assert rc == 0
    assert len(list(out.glob("*.md"))) == 1               # transcribed via the picker


def test_main_action_flag_skips_menu(tmp_path, monkeypatch):
    """Passing a direct-run flag (e.g. --dry-run/--out) skips the picker even in a terminal."""
    def _boom(*_a, **_k):
        raise AssertionError("action flags mean a direct run - the picker must not open")

    monkeypatch.setattr(whispergram, "run_menu", _boom)
    monkeypatch.setattr(whispergram, "_discover_chats", _boom)
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(True))
    _write_tg_chat(tmp_path / "chat", "Alex")
    out = tmp_path / "m.md"
    rc = main(["--dry-run", str(tmp_path / "chat"), "--out", str(out)])
    assert rc == 0 and out.exists()


def test_main_no_menu_forces_direct_run(tmp_path, monkeypatch):
    """--no-menu transcribes directly even in a terminal, without opening the picker."""
    def _boom(*_a, **_k):
        raise AssertionError("--no-menu must skip the picker")

    monkeypatch.setattr(whispergram, "run_menu", _boom)
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(True))
    monkeypatch.setattr(whispergram, "load_model", lambda *a, **k: object())
    monkeypatch.setattr(whispergram, "make_transcriber", lambda *a, **k: (lambda p: "[x]"))
    chat = tmp_path / "chat"
    _write_tg_chat(chat, "Alex")
    rc = main(["--no-menu", "--no-describe", str(chat)])   # bare-ish + --no-menu -> direct
    assert rc == 0 and (chat / "merged_chat.md").exists()


def test_main_bare_non_tty_single_export_runs_direct(tmp_path, monkeypatch):
    """A bare run in a single export folder with NO terminal (cron/pipe) transcribes directly -
    it must never open the picker or block on input."""
    def _boom(*_a, **_k):
        raise AssertionError("no TTY -> the picker must not open")

    monkeypatch.setattr(whispergram, "run_menu", _boom)
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(False))   # cron/pipe: no TTY
    monkeypatch.setattr(whispergram, "load_model", lambda *a, **k: object())
    monkeypatch.setattr(whispergram, "make_transcriber", lambda *a, **k: (lambda p: "[x]"))
    monkeypatch.setattr(whispergram, "_hq_available", lambda: False)
    monkeypatch.setattr(whispergram, "make_describer", lambda *a, **k: None)
    chat = tmp_path / "chat"
    _write_tg_chat(chat, "Alex")
    rc = main([str(chat)])                                # truly bare, non-TTY -> direct run
    assert rc == 0 and (chat / "merged_chat.md").exists()


def test_no_menu_flag_parsed():
    assert _parse_args(["--no-menu"]).no_menu is True
    assert _parse_args([]).no_menu is False


def test_run_menu_shows_version_and_author_banner(tmp_path, monkeypatch, capsys):
    _write_tg_chat(tmp_path / "a", "A")
    answers = iter(["1", "2", "", ""])
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))
    run_menu(_parse_args(["--menu", str(tmp_path)]))
    out = capsys.readouterr().out
    assert f"whispergram v{whispergram.__version__}" in out   # version shown in the banner
    assert "David Malko" in out                               # author shown


def test_choose_ocr_langs(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda *a: "1,2,3")
    assert whispergram._choose_ocr_langs("eng") == "eng+ukr+rus"   # numbers -> codes (sorted)
    monkeypatch.setattr("builtins.input", lambda *a: "1-3")
    assert whispergram._choose_ocr_langs("eng") == "eng+ukr+rus"   # a range works too
    monkeypatch.setattr("builtins.input", lambda *a: "deu+fra")
    assert whispergram._choose_ocr_langs("eng") == "deu+fra"        # raw codes pass through
    monkeypatch.setattr("builtins.input", lambda *a: "   ")
    assert whispergram._choose_ocr_langs("ukr+rus+eng") == "ukr+rus+eng"  # empty keeps current
    assert "tessdata_best" in capsys.readouterr().out              # points to the full code list


def test_main_hints_when_nested_but_not_interactive(tmp_path, monkeypatch):
    """Without a TTY we can't prompt, so main points the user at --menu rather than hanging."""
    _write_tg_chat(tmp_path / "tg", "Alex")
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(False))
    with pytest.raises(SystemExit) as exc:
        main(["--dry-run", str(tmp_path)])
    assert "--menu" in str(exc.value)


def test_main_does_not_auto_menu_when_folder_is_an_export(tmp_path, monkeypatch):
    """When the folder is itself a chat export, it's processed directly - discovery never runs."""
    def _boom(*_a, **_k):
        raise AssertionError("_discover_chats must not run for a real export folder")

    monkeypatch.setattr(whispergram, "_discover_chats", _boom)
    out = tmp_path / "m.md"
    rc = main(["--dry-run", FIXTURE, "--out", str(out)])
    assert rc == 0 and out.exists()


def test_run_menu_uses_provided_chats_without_rescanning(tmp_path, monkeypatch):
    """run_menu(chats=...) reuses a pre-discovered list (the auto-menu path) - no second scan."""
    def _boom(*_a, **_k):
        raise AssertionError("run_menu must not scan when chats are provided")

    monkeypatch.setattr(whispergram, "_discover_chats", _boom)
    _write_tg_chat(tmp_path / "a", "A")
    chats = [{"dir": str(tmp_path / "a"), "platform": "Telegram", "name": "A",
              "total": 1, "voice": 1, "photo": 0, "video": 0}]
    answers = iter(["1", "2", "", ""])
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))
    ns = _parse_args(["--menu", str(tmp_path)])
    dirs, ns = run_menu(ns, chats=chats)
    assert dirs == [str(tmp_path / "a")]


def test_resolve_compute_type_cpu_and_explicit():
    assert whispergram._resolve_compute_type("cpu", "auto") == "int8"       # CPU auto -> int8
    assert whispergram._resolve_compute_type("cpu", "float32") == "float32"  # explicit wins on CPU
    assert whispergram._resolve_compute_type("cuda", "int8") == "int8"      # explicit wins on GPU


def test_resolve_compute_type_gpu_auto_by_vram(monkeypatch):
    monkeypatch.setattr(whispergram, "_gpu_free_mib", lambda: 8000)
    assert whispergram._resolve_compute_type("cuda", "auto") == "float16"      # roomy GPU
    monkeypatch.setattr(whispergram, "_gpu_free_mib", lambda: 4096)
    assert whispergram._resolve_compute_type("cuda", "auto") == "int8_float16"  # 4 GB card -> int8
    monkeypatch.setattr(whispergram, "_gpu_free_mib", lambda: None)
    assert whispergram._resolve_compute_type("cuda", "auto") == "float16"      # unknown -> default


def test_format_reactions():
    tg = [
        {"type": "emoji", "emoji": "👍", "count": 2, "recent": [{"from": "Bob"}, {"from": "Mia"}]},
        {"type": "custom_emoji", "document_id": "123", "count": 1, "recent": [{"from": "Al"}]},
    ]
    assert whispergram._format_reactions(tg) == "👍 x2 (Bob, Mia), [custom] (Al)"
    one = [{"emoji": "❤", "count": 1, "recent": []}]
    assert whispergram._format_reactions(one) == "❤"          # count 1, no authors -> bare emoji
    assert whispergram._format_reactions([]) == "" and whispergram._format_reactions(None) == ""


def test_reply_target_label():
    assert whispergram._reply_target_label({"from": "Al", "text": "hi there"}) == 'Al: "hi there"'
    long = whispergram._reply_target_label({"from": "Al", "text": "x" * 60})
    assert long.startswith('Al: "') and long.endswith('..."')          # truncated
    voice = {"from": "Al", "media_type": "voice_message"}
    assert whispergram._reply_target_label(voice) == 'Al: "voice"'     # media -> kind label
    assert whispergram._reply_target_label(None) == ""


def test_build_transcript_reply_and_reactions():
    msgs = [
        {"type": "message", "id": 1, "date": "2026-06-20T10:00:00", "from": "You",
         "text": "got the files?"},
        {"type": "message", "id": 2, "date": "2026-06-20T10:01:00", "from": "Al", "text": "yes",
         "reply_to_message_id": 1,
         "reactions": [{"emoji": "👍", "count": 1, "recent": [{"from": "You"}]}]},
    ]
    lines, _ = build_transcript(msgs, "/x", lambda p: "[x]")
    assert lines[0] == "[2026-06-20 10:00] You: got the files?"
    assert lines[1] == ('[2026-06-20 10:01] Al: yes | reply to You: "got the files?" '
                        "| reactions: 👍 (You)")


def test_forward_author():
    fa = whispergram._forward_author
    assert fa({"from": "B", "text": "hi"}) is None                    # not a forward
    assert fa({"forwarded_from": "Al", "forwarded_from_id": "user1"}) == "Al"
    assert fa({"forwarded_from": " Al "}) == "Al"                     # hidden forward: name only
    assert fa({"forwarded_from": None}) == "Unknown"                  # deleted account -> null
    assert fa({"forwarded_from": ""}) == "Unknown"
    assert fa({"forwarded_from": {"odd": "shape"}}) == "Unknown"      # never crashes on bad JSON


def test_build_transcript_forwarded_at_every_line_site(tmp_path):
    """Issue #32: a forwarded message keeps the forwarder as sender AND names the original author,
    on every line shape (transcribed note, described photo/media, marker, plain text)."""
    for name in ("v.ogg", "p.jpg", "s.webp"):
        (tmp_path / name).write_bytes(b"x")
    fwd = {"forwarded_from": "A", "forwarded_from_id": "user1"}
    base = {"type": "message", "date": "2026-08-05T13:10:00", "from": "B"}
    msgs = [
        {**base, **fwd, "id": 1, "media_type": "voice_message", "duration_seconds": 42,
         "file": "v.ogg"},
        {**base, **fwd, "id": 2, "photo": "p.jpg"},
        {**base, **fwd, "id": 3, "media_type": "sticker", "sticker_emoji": "OK", "file": "s.webp"},
        {**base, **fwd, "id": 4, "file_name": "r.pdf", "file": "(File not included.)"},
        {**base, **fwd, "id": 5, "text": "decision: ship it"},
        {**base, "id": 6, "text": "my own words"},                     # not forwarded: unchanged
    ]
    lines, stats = build_transcript(
        msgs, str(tmp_path), lambda p: "<tx>", describe=lambda p: "<ocr>",
        media_describe=lambda p: "<desc>", describe_media=frozenset({"sticker"}),
    )
    assert lines == [
        "[2026-08-05 13:10] B (voice 42s): <tx> | forwarded from A",
        "[2026-08-05 13:10] B (photo, text): <ocr> | forwarded from A",
        "[2026-08-05 13:10] B (sticker OK, described): <desc> | forwarded from A",
        "[2026-08-05 13:10] B (file: r.pdf [not exported]) | forwarded from A",
        "[2026-08-05 13:10] B: decision: ship it | forwarded from A",
        "[2026-08-05 13:10] B: my own words",
    ]
    assert sum(stats.values()) == len(msgs)                               # zero-drop invariant


def test_forwarded_annotation_precedes_reply_and_reactions():
    msgs = [
        {"type": "message", "id": 1, "date": "2026-06-20T10:00:00", "from": "You", "text": "ok?"},
        {"type": "message", "id": 2, "date": "2026-06-20T10:01:00", "from": "Al",
         "forwarded_from": None, "media_type": "video_message", "duration_seconds": 5,
         "file": "(File not included.)", "reply_to_message_id": 1,
         "reactions": [{"emoji": "👍", "count": 1, "recent": [{"from": "You"}]}]},
    ]
    lines, _ = build_transcript(msgs, "/x", lambda p: "[x]")
    assert lines[1] == ('[2026-06-20 10:01] Al (video-note 5s): [not exported] '
                        '| forwarded from Unknown | reply to You: "ok?" | reactions: 👍 (You)')


def test_instagram_reactions_normalized_and_rendered(tmp_path):
    d = tmp_path / "thread"
    d.mkdir()
    (d / "message_1.json").write_text(json.dumps({
        "participants": [{"name": "A"}, {"name": "B"}], "title": "T",
        "messages": [
            {"sender_name": "A", "timestamp_ms": 1000, "content": "hey",
             "reactions": [{"reaction": "😂", "actor": "B"}, {"reaction": "😂", "actor": "A"}]},
        ],
    }))
    msgs, _ = whispergram._normalize_instagram(str(d))
    lines, _ = build_transcript(msgs, str(d), lambda p: "[x]")
    assert any("| reactions: 😂 x2 (B, A)" in ln for ln in lines)   # grouped, both actors


def test_gpu_free_mib_none_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(whispergram.shutil, "which", lambda _n: None)
    assert whispergram._gpu_free_mib() is None


def test_compute_type_flag_parsed():
    assert _parse_args(["--compute-type", "int8_float16"]).compute_type == "int8_float16"
    assert _parse_args([]).compute_type == "auto"                             # default is auto


def test_date_span_and_fmt():
    msgs = [{"date": "2025-03-02T00:00:00"}, {"foo": 1}, {"date": "2025-01-05T12:00:00"}]
    assert whispergram._date_span(msgs) == ("2025-01-05", "2025-03-02")   # min/max, undated ignored
    assert whispergram._date_span([{"foo": 1}]) == ("", "")              # none dated
    assert whispergram._fmt_dates("2026-06-20", "2026-06-20") == "2026-06-20"          # one day
    assert whispergram._fmt_dates("2024-01-01", "2024-12-31") == "2024-01-01..2024-12-31"  # range
    assert whispergram._fmt_dates("", "") == ""                                        # unknown


def test_chat_summary_includes_date_span(tmp_path):
    d = tmp_path / "tg"
    d.mkdir()
    (d / "result.json").write_text(json.dumps({"name": "Span", "messages": [
        {"type": "message", "date": "2024-06-21T10:00:00", "from": "A", "text": "hi"},
        {"type": "message", "date": "2025-11-01T09:30:00", "from": "A", "text": "bye"},
    ]}))
    s = whispergram._chat_summary(str(d))
    assert s["first"] == "2024-06-21" and s["last"] == "2025-11-01"


def test_sort_chats_orders():
    chats = [
        {"name": "Bravo", "voice": 5, "total": 10, "last": "2025-01-01"},
        {"name": "alpha", "voice": 2, "total": 99, "last": "2026-12-31"},
        {"name": "Charlie", "voice": 5, "total": 3, "last": "2024-06-01"},
    ]
    names = lambda k: [c["name"] for c in whispergram._sort_chats(chats, k)]  # noqa: E731
    assert names("voice") == ["Bravo", "Charlie", "alpha"]      # voice desc, total tiebreak
    assert names("messages") == ["alpha", "Bravo", "Charlie"]   # total desc
    assert names("recent") == ["alpha", "Bravo", "Charlie"]     # last date desc
    assert names("name") == ["alpha", "Bravo", "Charlie"]       # A-Z, case-insensitive
    assert names("nonsense")[0] == "Bravo"                      # unknown key -> voice default


def test_sort_flag_parsed():
    assert _parse_args(["--sort", "recent"]).sort == "recent"
    assert _parse_args([]).sort == "voice"                      # default


def test_chat_summary_skips_top_level_list_json(tmp_path):
    """A folder whose *.json is a top-level list (e.g. Instagram's your_chat_information.json)
    is not a chat and must not crash _chat_summary."""
    d = tmp_path / "messages"
    d.mkdir()
    (d / "your_chat_information.json").write_text(json.dumps(["Alex", "Maria"]))
    assert whispergram._chat_summary(str(d)) is None


def test_is_instagram_export_false_for_list_message1(tmp_path):
    d = tmp_path / "t"
    d.mkdir()
    (d / "message_1.json").write_text(json.dumps([1, 2, 3]))   # a list, not the expected object
    assert is_instagram_export(str(d)) is False               # must return False, not raise


def test_discover_chats_survives_non_dict_json(tmp_path):
    """A stray list-JSON in the tree must be skipped, not abort the whole scan."""
    _write_tg_chat(tmp_path / "good", "Alex")
    bad = tmp_path / "messages"
    bad.mkdir()
    (bad / "your_chat_information.json").write_text(json.dumps([{"x": 1}]))
    chats = _discover_chats(str(tmp_path))
    assert [c["name"] for c in chats] == ["Alex"]             # good chat found, bad folder skipped


def test_has_export_json_survives_list_json(tmp_path):
    d = tmp_path / "messages"
    d.mkdir()
    (d / "your_chat_information.json").write_text(json.dumps(["a", "b"]))  # top-level list
    assert whispergram._has_export_json(str(d)) is False      # must return False, not raise


def test_normalize_instagram_tolerates_malformed_items(tmp_path):
    """Non-dict message/media/sticker/share entries must be skipped, not crash the thread."""
    d = tmp_path / "thread"
    d.mkdir()
    (d / "message_1.json").write_text(json.dumps({
        "participants": [{"name": "A"}, {"name": "B"}],
        "title": "T",
        "messages": [
            "not a dict",                                          # bogus message entry
            {"sender_name": "A", "timestamp_ms": 1000,
             "audio_files": ["oops", {"uri": "x/audio/v.mp4"}],    # one bad item, one good
             "sticker": "notadict", "share": "notadict"},
            {"sender_name": "B", "timestamp_ms": 2000, "content": "hi"},
        ],
    }))
    msgs, _name = whispergram._normalize_instagram(str(d))
    assert any(m.get("media_type") == "voice_message" for m in msgs)  # good audio survived
    assert any(m.get("text") == "hi" for m in msgs)                   # text survived


def test_main_skips_folder_whose_json_is_a_list(tmp_path):
    """Pointing directly at a folder whose only JSON is a top-level list is skipped, not a crash."""
    d = tmp_path / "messages"
    d.mkdir()
    (d / "your_chat_information.json").write_text(json.dumps(["x"]))
    assert main(["--dry-run", str(d)]) == 0                    # graceful skip, rc 0


# --- failed notes: counted, never cached, tried again (v1.6.3) --------------------------
class _ScriptedModel(_FakeModel):
    """Transcribes a file as ``text of <name>`` and raises for every path that *fails* accepts."""

    def __init__(self, fails=lambda path: False):
        super().__init__()
        self.fails = fails
        self.languages = []

    def transcribe(self, path, language=None, vad_filter=True, **kw):
        name = os.path.basename(path)
        self.calls.append(name)
        self.languages.append(language)
        if self.fails(path):
            raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
        return [_FakeSeg(f"text of {name}")], None


def _voice_chat(folder, notes=3, name="Alex"):
    """A Telegram chat of *notes* voice notes (a1.ogg, a2.ogg, ...) with all files present."""
    (folder / "voice_messages").mkdir(parents=True)
    messages = []
    for i in range(1, notes + 1):
        (folder / "voice_messages" / f"a{i}.ogg").write_bytes(b"x" * i)
        messages.append({"id": i, "type": "message", "date": f"2026-06-20T10:0{i}:00",
                         "from": name, "media_type": "voice_message", "duration_seconds": 5,
                         "file": f"voice_messages/a{i}.ogg"})
    (folder / "result.json").write_text(
        json.dumps({"name": name, "messages": messages}), encoding="utf-8")
    return folder


def _run_with(monkeypatch, model, *argv):
    """main() for real - queue, cache, output - with *model* in place of a loaded Whisper model."""
    monkeypatch.setattr(whispergram, "load_model", lambda *a, **k: model)
    return main([*map(str, argv), "--no-describe"])


def _no_model(*_a, **_k):
    raise AssertionError("the Whisper model must not be loaded for this")


def _merged(chat):
    return (chat / "merged_chat.md").read_text(encoding="utf-8").splitlines()


def _cache_entries(chat):
    raw = (chat / ".whispergram_cache.json").read_text(encoding="utf-8")
    return json.loads(raw)["entries"]


def test_failed_notes_are_counted_and_exit_nonzero(tmp_path, monkeypatch, capsys):
    """An unattended run must be able to tell "every note failed" from a clean run."""
    chat = _voice_chat(tmp_path / "chat")
    assert _run_with(monkeypatch, _ScriptedModel(lambda path: True), chat) == 1
    out = capsys.readouterr().out
    assert "0 transcribed, 3 failed" in out
    assert not any(line.startswith("OK") for line in out.splitlines())
    assert [line.rpartition(": ")[2] for line in _merged(chat)] == ["[transcription failed]"] * 3


def test_clean_run_line_is_unchanged(tmp_path, monkeypatch, capsys):
    chat = _voice_chat(tmp_path / "chat")
    assert _run_with(monkeypatch, _ScriptedModel(), chat) == 0
    assert (f"OK  {chat / 'merged_chat.md'}  (3 lines, 3 transcribed, 0 described, "
            "0 not exported)") in capsys.readouterr().out.splitlines()


def test_only_failed_notes_are_tried_again(tmp_path, monkeypatch):
    chat = _voice_chat(tmp_path / "chat")
    assert _run_with(monkeypatch, _ScriptedModel(lambda p: p.endswith("a2.ogg")), chat) == 1
    assert "[transcription failed]" not in _cache_entries(chat).values()

    fixed = _ScriptedModel()                               # the user repaired the setup
    assert _run_with(monkeypatch, fixed, chat) == 0
    assert fixed.calls == ["a2.ogg"]                       # finished notes come from the cache
    assert _merged(chat) == [f"[2026-06-20 10:0{i}] Alex (voice 5s): text of a{i}.ogg"
                             for i in (1, 2, 3)]


def test_failure_marker_cached_by_an_older_version_is_tried_again(tmp_path, monkeypatch):
    """Up to 1.6.2 the marker was cached like a transcript: upgrading must be enough to heal it."""
    chat = _voice_chat(tmp_path / "chat", notes=2)
    keys = [_cache_key("whisper:large-v3:None", str(chat / "voice_messages" / f"a{i}.ogg"),
                       str(chat)) for i in (1, 2)]
    (chat / ".whispergram_cache.json").write_text(json.dumps({"version": 1, "entries": {
        keys[0]: "kept", keys[1]: "[transcription failed]"}}), encoding="utf-8")

    model = _ScriptedModel()
    assert _run_with(monkeypatch, model, chat) == 0
    assert model.calls == ["a2.ogg"]                       # the good transcript is not redone
    assert _cache_entries(chat) == {keys[0]: "kept", keys[1]: "text of a2.ogg"}


def test_failed_notes_do_not_stop_the_queue(tmp_path, monkeypatch, capsys):
    bad, good = _voice_chat(tmp_path / "bad", name="Bad"), _voice_chat(tmp_path / "good", 2, "Good")
    out_dir = tmp_path / "all"
    model = _ScriptedModel(lambda path: str(bad) in path)
    assert _run_with(monkeypatch, model, bad, good, "--out-dir", out_dir) == 1
    assert "[transcription failed]" in (out_dir / "Bad.md").read_text(encoding="utf-8")
    assert "text of a2.ogg" in (out_dir / "Good.md").read_text(encoding="utf-8")
    summary = capsys.readouterr().out.split("Good.md", 1)[1]
    assert f"{bad}: 3 voice/video note(s) failed" in summary and str(good) not in summary


class _FakeContainer:
    """What ``av.open`` returns, reduced to the list of audio tracks."""

    def __init__(self, audio):
        self.streams = types.SimpleNamespace(audio=audio)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


@pytest.mark.parametrize("tracks, expected", [
    ([], "[no speech]"),                                   # nothing to transcribe, nothing to retry
    (["track"], "[transcription failed]"),                 # there is audio, so this is a failure
])
def test_video_without_a_sound_track_is_not_a_failure(monkeypatch, tracks, expected):
    """The decoder raises IndexError on a silent clip. That is a finished item, not an error that
    would keep every later run at a non-zero exit code."""
    fake_av = types.SimpleNamespace(open=lambda path: _FakeContainer(tracks))
    monkeypatch.setitem(sys.modules, "av", fake_av)
    assert make_transcriber(_ScriptedModel(lambda path: True), None)("clip.mp4") == expected


# --- resume cache: what may and may not be served from it (v1.6.3) -----------------------
def test_dry_run_and_no_cache_leave_the_cache_alone(tmp_path, monkeypatch):
    chat, cache = _voice_chat(tmp_path / "chat"), tmp_path / "chat" / ".whispergram_cache.json"
    main(["--dry-run", str(chat)])
    _run_with(monkeypatch, _ScriptedModel(), chat, "--no-cache")
    assert not cache.exists()                              # neither writes one ...

    _run_with(monkeypatch, _ScriptedModel(), chat)
    before, model = cache.read_bytes(), _ScriptedModel()
    main(["--dry-run", str(chat)])
    _run_with(monkeypatch, model, chat, "--no-cache")
    assert len(model.calls) == 3 and cache.read_bytes() == before  # ... or uses an existing one


def test_other_model_or_language_transcribes_again(tmp_path, monkeypatch, fake_whisper):
    chat = _voice_chat(tmp_path / "chat", notes=1)
    for argv in ([], ["--model", "medium"], ["--lang", "uk"]):
        first, second = _ScriptedModel(), _ScriptedModel()
        _run_with(monkeypatch, first, chat, *argv)
        _run_with(monkeypatch, second, chat, *argv)
        assert (first.calls, second.calls) == (["a1.ogg"], []), argv


def _photo_chat(folder):
    (folder / "photos").mkdir(parents=True)
    (folder / "photos" / "p.jpg").write_bytes(b"jpeg")
    (folder / "result.json").write_text(json.dumps({"name": "Alex", "messages": [
        {"id": 1, "type": "message", "date": "2026-06-20T10:00:00", "from": "A",
         "photo": "photos/p.jpg"}]}), encoding="utf-8")
    return folder


def _read_photo(monkeypatch, chat, *argv, caption="a whiteboard", text="Login -> API", hq=False):
    """One real ``--ocr`` run over a one-photo chat. Returns what the transcript says about the
    photo and which engines ran for it; ``caption=None`` means no describer is installed."""
    ran = []

    def engine(name, result):
        def read(_path):
            ran.append(name)
            return result
        return read

    describer = None if caption is None else engine("caption", caption)
    monkeypatch.setattr(whispergram, "load_model", lambda *a, **k: object())
    monkeypatch.setattr(whispergram, "_hq_available", lambda: hq)
    monkeypatch.setattr(whispergram, "make_hq_describer", lambda *a, **k: describer)
    monkeypatch.setattr(whispergram, "make_describer", lambda *a, **k: describer)
    monkeypatch.setattr(whispergram, "make_ocr", lambda _lang: engine("text", text))
    assert main([str(chat), "--ocr", *argv]) == 0
    return _merged(chat)[0].partition(" A ")[2], ran


_BOTH = "(photo, described): a whiteboard | text: Login -> API"


@pytest.mark.parametrize("text_only", [
    {"argv": ["--no-describe"]},                           # captions switched off
    {"argv": [], "caption": None},                         # captions not installed yet
])
def test_photo_text_is_not_reused_as_a_caption(tmp_path, monkeypatch, text_only):
    chat = _photo_chat(tmp_path / "chat")
    argv, extra = text_only["argv"], {k: v for k, v in text_only.items() if k != "argv"}
    assert _read_photo(monkeypatch, chat, *argv, **extra) == (
        "(photo, text): Login -> API", ["text"])
    assert _read_photo(monkeypatch, chat) == (_BOTH, ["caption"])  # the text is known already
    assert _read_photo(monkeypatch, chat) == (_BOTH, [])   # both results are cached apart
    assert _read_photo(monkeypatch, chat, *argv, **extra) == ("(photo, text): Login -> API", [])


@pytest.mark.parametrize("hq", [False, True])
@pytest.mark.parametrize("failed, again, shown", [
    ({"caption": ""}, "caption", "(photo, described): text: Login -> API"),
    ({"text": whispergram._Partial("")}, "text", "(photo, described): a whiteboard"),
])
def test_half_finished_photo_is_read_again(tmp_path, monkeypatch, hq, failed, again, shown):
    """One of the two engines failed (no model, no Tesseract): show what there is and ask that
    engine again on the next run, or the missing half never appears. The other one is done: where
    Tesseract is never installed, every run would spend hours on the same captions."""
    chat = _photo_chat(tmp_path / "chat")
    assert _read_photo(monkeypatch, chat, hq=hq, **failed) == (shown, ["caption", "text"])
    cache = chat / ".whispergram_cache.json"
    written = cache.stat().st_mtime_ns
    for _ in range(2):
        assert _read_photo(monkeypatch, chat, hq=hq, **failed) == (shown, [again])
    assert cache.stat().st_mtime_ns == written             # nothing new, nothing to write
    assert _read_photo(monkeypatch, chat, hq=hq) == (_BOTH, [again])
    assert _read_photo(monkeypatch, chat, hq=hq) == (_BOTH, [])


def test_finished_photo_takes_one_cache_entry(tmp_path, monkeypatch):
    """Every item writes the whole cache again: the halves are stored only while one is missing."""
    chat = _photo_chat(tmp_path / "chat")
    _read_photo(monkeypatch, chat)
    assert list(_cache_entries(chat).values()) == ["a whiteboard | text: Login -> API"]


def test_photo_without_text_is_finished(tmp_path, monkeypatch):
    chat = _photo_chat(tmp_path / "chat")
    done = "(photo, described): a whiteboard"
    assert _read_photo(monkeypatch, chat, text="") == (done, ["caption", "text"])
    assert _read_photo(monkeypatch, chat, text="") == (done, [])


def _old_photo_cache(chat, engine, entries):
    """A cache as 1.6.2 wrote it, with *entries* ``{file name: value}`` under one photo engine."""
    stored = {_cache_key(engine, str(chat / "photos" / name), str(chat)): value
              for name, value in entries.items()}
    (chat / ".whispergram_cache.json").write_text(
        json.dumps({"version": 1, "entries": stored}), encoding="utf-8")


_BLIP = "photo:blip:Salesforce/blip-image-captioning-large:ocr:eng"


_HQ = "photo:qwen2-vl:ocr:eng"


@pytest.mark.parametrize("engine, old, now, ran", [
    # 1.6.2 kept text read with captions off under the key of a caption plus text ...
    (_BLIP, {"p.jpg": "Login -> API"}, _BOTH, ["caption", "text"]),
    # ... but when any photo of that cache shows both, captions were on for all of them.
    (_BLIP, {"p.jpg": "a cat", "q.jpg": "a dog | text: Rex"}, "(photo, described): a cat", []),
    (_BLIP, {"p.jpg": "a cat | text: Tom"}, "(photo, described): a cat | text: Tom", []),
    (_HQ, {"p.jpg": "a cat", "q.jpg": "a dog | text: Rex"}, "(photo, described): a cat", []),
    # The HQ describer never shared its key with text-only runs, so this is a caption. But no photo
    # shows any text: the OCR may have failed on all of them, and only that is tried again.
    (_HQ, {"p.jpg": "a cat"}, "(photo, described): a cat | text: Login -> API", ["text"]),
    # A result that starts with "text:" is one whose caption failed.
    (_BLIP, {"p.jpg": "text: Login -> API"}, _BOTH, ["caption", "text"]),
    (_HQ, {"p.jpg": "text: Login -> API"}, _BOTH, ["caption", "text"]),
])
def test_photo_results_of_an_older_cache(tmp_path, monkeypatch, engine, old, now, ran):
    """Finished results of 1.6.2 keep working; those it stored by mistake are read again, once."""
    chat = _photo_chat(tmp_path / "chat")
    _old_photo_cache(chat, engine, old)
    assert _read_photo(monkeypatch, chat, hq=engine == _HQ) == (now, ran)
    assert _read_photo(monkeypatch, chat, hq=engine == _HQ) == (now, [])


@pytest.mark.parametrize("engine, first", [(_BLIP, ["caption", "text"]), (_HQ, ["text"])])
def test_older_cache_where_the_ocr_never_works(tmp_path, monkeypatch, engine, first):
    """Without Tesseract 1.6.2 cached the captions alone. After the update they are made once more
    at most, not on every run."""
    chat, no_ocr = _photo_chat(tmp_path / "chat"), whispergram._Partial("")
    _old_photo_cache(chat, engine, {"p.jpg": "a whiteboard"})
    for ran in (first, ["text"], ["text"]):
        assert _read_photo(monkeypatch, chat, text=no_ocr, hq=engine == _HQ) == (
            "(photo, described): a whiteboard", ran)


def test_reread_photo_without_text_is_not_read_every_time(tmp_path, monkeypatch):
    """After the one new look at an old entry the cache is known to be good."""
    chat = _photo_chat(tmp_path / "chat")
    _old_photo_cache(chat, _BLIP, {"p.jpg": "a cat"})
    done = "(photo, described): a whiteboard"
    assert _read_photo(monkeypatch, chat, text="") == (done, ["caption", "text"])
    assert _read_photo(monkeypatch, chat, text="") == (done, [])


def test_ocr_failure_is_told_apart_from_a_photo_without_text(monkeypatch, capsys):
    """Both come back empty; only the failure is marked as something to try again."""
    def image_to_string(image, lang):
        if image == "broken.jpg":
            raise RuntimeError("Error opening data file ukr.traineddata")
        return " \n"

    fake = types.ModuleType("pytesseract")
    fake.image_to_string, fake.pytesseract = image_to_string, types.SimpleNamespace()
    pil = types.ModuleType("PIL")
    pil.Image = types.SimpleNamespace(open=lambda path: path)
    monkeypatch.setitem(sys.modules, "pytesseract", fake)
    monkeypatch.setitem(sys.modules, "PIL", pil)
    read = whispergram.make_ocr("ukr")
    assert read("blank.jpg") == "" and not isinstance(read("blank.jpg"), whispergram._Partial)
    assert read("broken.jpg") == "" and isinstance(read("broken.jpg"), whispergram._Partial)
    assert "OCR unavailable" in capsys.readouterr().out


def test_cache_that_cannot_be_written_warns_once(tmp_path, monkeypatch, capsys):
    """A locked or read-only folder: say that progress is not saved, leave no temp file behind."""
    def locked(_src, _dst):
        raise PermissionError(13, "The file is being used by another process")

    monkeypatch.setattr(whispergram.os, "replace", locked)
    cache = _Cache(str(tmp_path / ".whispergram_cache.json"))
    cache.put("a", "one")
    cache.put("b", "two")
    out = capsys.readouterr().out
    assert out.count("resume cache") == 1 and "being used by another process" in out
    assert os.listdir(tmp_path) == []
    assert (cache.get("a"), cache.get("b")) == ("one", "two")   # still good for this run


def test_damaged_cache_is_kept_aside(tmp_path, capsys):
    """A cache that does not parse used to be treated as empty and overwritten without a word."""
    path = tmp_path / ".whispergram_cache.json"
    damaged = '{"version": 1, "entries": {"k": "hours of work",}}'
    path.write_text(damaged, encoding="utf-8")
    _Cache(str(path)).put("new", "text")
    assert "damaged" in capsys.readouterr().out
    assert (tmp_path / ".whispergram_cache.json.bad").read_text(encoding="utf-8") == damaged
    assert _Cache(str(path)).get("new") == "text"


@pytest.mark.parametrize("content", ["[]", "null", '{"version": 1, "entries": null}', "{}"])
def test_cache_of_an_unexpected_shape_never_breaks_a_run(tmp_path, content):
    path = tmp_path / ".whispergram_cache.json"
    path.write_text(content, encoding="utf-8")
    cache = _Cache(str(path))
    assert cache.get("k") is None
    cache.put("k", "v")
    assert _Cache(str(path)).get("k") == "v"


def test_cache_that_cannot_be_read_is_not_overwritten(tmp_path, monkeypatch, capsys):
    """A lock or a network hiccup at the start must not cost the finished work on disk."""
    path, real_open = tmp_path / ".whispergram_cache.json", open
    _Cache(str(path)).put("k", "hours of work")

    def locked(file, *args, **kw):
        if str(file) == str(path):
            raise PermissionError(13, "The file is being used by another process")
        return real_open(file, *args, **kw)

    with monkeypatch.context() as patched:
        patched.setattr("builtins.open", locked)
        _Cache(str(path)).put("new", "text")
    assert "cannot be read" in capsys.readouterr().out
    assert _Cache(str(path)).get("k") == "hours of work"


# --- checks before the model loads, and the model load itself (v1.6.3) -------------------
@pytest.fixture
def fake_whisper(monkeypatch):
    """A stand-in ``faster_whisper`` package. ``opened`` lists every WhisperModel that was asked
    for, ``error(device, compute)`` may return the exception such an attempt raises. ``heard`` lists
    what the models had to transcribe, ``gpu_error`` is what a CUDA model raises when it starts."""
    pkg = types.ModuleType("faster_whisper")
    pkg.opened, pkg.batches, pkg.error = [], [], lambda device, compute: None
    pkg.heard, pkg.gpu_error = [], None

    class WhisperModel(_ScriptedModel):
        def __init__(self, name, device="auto", compute_type="default"):
            super().__init__()
            self.device = device
            pkg.opened.append((name, device, compute_type))
            error = pkg.error(device, compute_type)
            if error is not None:
                raise error

        def transcribe(self, audio, **kw):
            return self._segments(audio, kw), None

        def _segments(self, audio, options):
            """Lazy like the real ones: the model only runs while they are read."""
            pkg.heard.append((self.device, audio, options))
            if self.device == "cuda" and pkg.gpu_error is not None:
                if len(pkg.heard) > 1:
                    pytest.fail("the failed CUDA model was used again: the real one hangs there")
                raise pkg.gpu_error
            if isinstance(audio, str):
                yield from super().transcribe(audio, **options)[0]

    class BatchedInferencePipeline:
        def __init__(self, model):
            self.model = model

        def transcribe(self, path, **kw):
            pkg.batches.append((os.path.basename(path), kw))
            return [_FakeSeg(" two "), _FakeSeg("parts")], None

    tokenizer = types.ModuleType("faster_whisper.tokenizer")
    tokenizer._LANGUAGE_CODES = ("en", "ru", "uk")
    pkg.WhisperModel, pkg.BatchedInferencePipeline = WhisperModel, BatchedInferencePipeline
    monkeypatch.setitem(sys.modules, "faster_whisper", pkg)
    monkeypatch.setitem(sys.modules, "faster_whisper.tokenizer", tokenizer)
    monkeypatch.setitem(sys.modules, "numpy", types.SimpleNamespace(       # comes with the real one
        zeros=lambda size, dtype: [0.0] * size))
    monkeypatch.setitem(sys.modules, "torch", None)                        # not installed
    monkeypatch.setattr(whispergram, "_register_cuda_dll_dirs", lambda: None)
    monkeypatch.setattr(whispergram, "_gpu_free_mib", lambda: None)
    return pkg


def test_unknown_language_stops_before_the_model_loads(tmp_path, monkeypatch, fake_whisper):
    """`ua` is a country code: every note would fail after the model has been loaded."""
    monkeypatch.setattr(whispergram, "load_model", _no_model)
    with pytest.raises(SystemExit) as exc:
        main([str(_voice_chat(tmp_path / "chat")), "--lang", "ua", "--no-describe"])
    assert "ua" in str(exc.value) and "en, ru, uk" in str(exc.value)


def test_language_code_is_lowercased(tmp_path, monkeypatch, fake_whisper):
    chat, model = _voice_chat(tmp_path / "chat", notes=1), _ScriptedModel()
    assert _run_with(monkeypatch, model, chat, "--lang", "UK") == 0
    assert model.languages == ["uk"]


def test_language_check_needs_faster_whisper_and_no_dry_run(tmp_path, monkeypatch, fake_whisper):
    """The dry run needs no dependency, and a missing one is load_model's to report."""
    chat = _voice_chat(tmp_path / "chat", notes=1)
    assert main(["--dry-run", str(chat), "--lang", "ua"]) == 0
    monkeypatch.setitem(sys.modules, "faster_whisper.tokenizer", None)      # import fails
    assert _run_with(monkeypatch, _ScriptedModel(), chat, "--lang", "ua") == 0


def test_offline_and_telemetry_are_set_before_faster_whisper_is_imported(tmp_path, monkeypatch):
    """huggingface_hub reads both settings once, when it is imported - and the language check is
    the first thing that imports it."""
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(var, "")                        # restored after the test
        monkeypatch.delenv(var)
    seen = []

    def check(lang):
        seen.append((os.environ.get("HF_HUB_OFFLINE"), os.environ.get("HF_HUB_DISABLE_TELEMETRY")))
        return lang

    monkeypatch.setattr(whispergram, "_check_lang", check)
    chat = _voice_chat(tmp_path / "chat", notes=1)
    _run_with(monkeypatch, _ScriptedModel(), chat, "--offline", "--lang", "uk")
    assert seen == [("1", "1")]


def test_gpu_failure_falls_back_to_the_cpu(fake_whisper, capsys):
    fake_whisper.error = lambda device, _c: RuntimeError("no GPU") if device == "cuda" else None
    assert whispergram.load_model("large-v3", "cuda") is not None
    assert fake_whisper.opened == [("large-v3", "cuda", "float16"), ("large-v3", "cpu", "int8")]
    assert "cuda failed (no GPU); falling back to CPU" in capsys.readouterr().out


_NO_CUBLAS = "Library cublas64_12.dll is not found or cannot be loaded"


def test_gpu_that_fails_at_the_first_note_falls_back_to_the_cpu(tmp_path, fake_whisper, capsys):
    """CTranslate2 loads cuBLAS at the first transcription. Without it the model loads, the first
    note fails and the second one hangs for good, so that must come out before the notes."""
    fake_whisper.gpu_error = RuntimeError(_NO_CUBLAS)
    chat = _voice_chat(tmp_path / "chat")
    assert main([str(chat), "--no-describe"]) == 0
    assert _merged(chat) == [f"[2026-06-20 10:0{i}] Alex (voice 5s): text of a{i}.ogg"
                             for i in (1, 2, 3)]
    assert fake_whisper.opened == [("large-v3", "cuda", "float16"), ("large-v3", "cpu", "int8")]
    out = capsys.readouterr().out
    assert f"cuda failed ({_NO_CUBLAS}); falling back to CPU" in out
    assert "pip install nvidia-cublas-cu12 nvidia-cudnn-cu12" in out
    assert "whispergram --setup-cuda-windows" in out       # the wheels alone are not found
    assert re.findall("^Model: .*", out, re.M) == ["Model: large-v3 on cpu (int8)"]


@pytest.mark.parametrize("error", [
    "CUDA failed with error out of memory",
    "Library libcublas.so.12 is not found or cannot be loaded",   # Linux: the hint is for Windows
])
def test_other_gpu_errors_give_no_install_hint(fake_whisper, capsys, error):
    fake_whisper.gpu_error = RuntimeError(error)
    assert whispergram.load_model("large-v3", "cuda").device == "cpu"
    out = capsys.readouterr().out
    assert f"cuda failed ({error}); falling back to CPU" in out and "pip install" not in out


def test_working_gpu_is_kept_after_a_short_try(fake_whisper, capsys):
    """The try must stay cheap: well below a second of audio, and a single token, because Whisper
    invents whole sentences for silence."""
    assert whispergram.load_model("large-v3", "cuda").device == "cuda"
    assert fake_whisper.opened == [("large-v3", "cuda", "float16")]
    [(device, audio, options)] = fake_whisper.heard
    assert device == "cuda" and 0 < len(audio) < 16000 and options["max_new_tokens"] == 1
    assert capsys.readouterr().out.splitlines() == ["Model: large-v3 on cuda (float16)"]


@pytest.mark.parametrize("torch, gpu_error", [
    ("import faster_whisper\nfaster_whisper.gpu_error = None", RuntimeError(_NO_CUBLAS)),
    ("raise OSError(127, 'cuDNN clash')", None),           # as with the DLLs of the NVIDIA wheels
])
def test_torch_is_imported_before_the_gpu_is_tried(tmp_path, monkeypatch, fake_whisper, torch,
                                                   gpu_error):
    """A CUDA build of torch loads its own cuBLAS when it is imported. The describer does that after
    the model is loaded and before the first note, so the try must not come earlier than that."""
    fake_whisper.gpu_error = gpu_error
    (tmp_path / "torch.py").write_text(torch)
    monkeypatch.syspath_prepend(tmp_path)
    del sys.modules["torch"]
    assert whispergram.load_model("large-v3", "cuda").device == "cuda"


def test_torch_is_not_imported_if_cublas_is_there_already(tmp_path, monkeypatch, fake_whisper):
    """After --setup-cuda-windows CTranslate2 has it, and importing torch takes seconds."""
    assert whispergram._cublas_is_loaded() is False
    monkeypatch.setattr(whispergram, "_cublas_is_loaded", lambda: True)
    (tmp_path / "torch.py").write_text("import faster_whisper\nfaster_whisper.has_torch = True")
    monkeypatch.syspath_prepend(tmp_path)
    del sys.modules["torch"]
    assert whispergram.load_model("large-v3", "cuda").device == "cuda"
    assert not hasattr(fake_whisper, "has_torch")


@pytest.mark.parametrize("compute", ["auto", "float32"])
def test_cpu_model_is_not_tried(fake_whisper, compute):
    assert whispergram.load_model("large-v3", "cpu", compute).device == "cpu"
    assert fake_whisper.heard == []


@pytest.mark.parametrize("device, attempts", [("cpu", 1), ("cuda", 2)])
def test_model_that_does_not_load_ends_with_a_message(fake_whisper, capsys, device, attempts):
    """An unknown model name is not a device problem: no traceback, and on the CPU no "falling
    back to CPU" either."""
    fake_whisper.error = lambda *_a: ValueError("Invalid model size 'no-such-model'")
    with pytest.raises(SystemExit) as exc:
        whispergram.load_model("no-such-model", device)
    assert "no-such-model" in str(exc.value) and "Invalid model size" in str(exc.value)
    assert len(fake_whisper.opened) == attempts
    assert ("falling back" in capsys.readouterr().out) == (device == "cuda")


def test_cpu_without_the_requested_precision_still_uses_int8(fake_whisper, capsys):
    """`--device cpu --compute-type float16` has always ended up on int8; scripts rely on it."""
    fake_whisper.error = lambda _d, compute: ValueError("no float16") if compute != "int8" else None
    assert whispergram.load_model("large-v3", "cpu", "float16") is not None
    assert fake_whisper.opened == [("large-v3", "cpu", "float16"), ("large-v3", "cpu", "int8")]
    out = capsys.readouterr().out
    assert "no float16" in out and "int8" in out and "cpu failed" not in out


def test_missing_faster_whisper_ends_with_a_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(SystemExit) as exc:
        whispergram.load_model("large-v3", "cpu")
    assert "faster-whisper is not installed" in str(exc.value)


def test_compute_type_typo_is_rejected(capsys):
    with pytest.raises(SystemExit) as exc:
        _parse_args(["--compute-type", "flaot16"])
    assert exc.value.code == 2 and "flaot16" in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["auto", "default", "int8", "int8_float16", "int8_bfloat16",
                                  "int8_float32", "int16", "float16", "bfloat16", "float32"])
def test_every_ctranslate2_compute_type_is_accepted(kind):
    assert _parse_args(["--compute-type", kind]).compute_type == kind


def test_batch_size_uses_the_batched_pipeline(tmp_path, monkeypatch, fake_whisper):
    chat = _voice_chat(tmp_path / "chat", notes=1)
    assert _run_with(monkeypatch, _ScriptedModel(), chat, "--batch-size", "8") == 0
    assert fake_whisper.batches == [
        ("a1.ogg", {"language": None, "vad_filter": True, "batch_size": 8})]
    assert _merged(chat) == ["[2026-06-20 10:01] Alex (voice 5s): two parts"]


def test_missing_ocr_packages_stop_before_the_model_loads(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pytesseract", None)
    monkeypatch.setattr(whispergram, "load_model", _no_model)
    with pytest.raises(SystemExit) as exc:
        main([str(_voice_chat(tmp_path / "chat")), "--ocr", "--no-describe"])
    assert "OCR needs pytesseract" in str(exc.value)


def test_folder_without_a_chat_does_not_load_the_model(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(whispergram, "load_model", _no_model)
    assert main([str(tmp_path), "--no-describe"]) == 0
    assert "no .json export found" in capsys.readouterr().out
    (tmp_path / "result.json").write_text("{ damaged", encoding="utf-8")
    assert main([str(tmp_path), "--no-describe"]) == 1     # still reported as a failure


def test_out_dir_that_cannot_be_created_stops_before_the_model_loads(tmp_path, monkeypatch):
    chat, blocker = _voice_chat(tmp_path / "chat"), tmp_path / "file"
    blocker.write_text("not a folder")
    monkeypatch.setattr(whispergram, "load_model", _no_model)
    with pytest.raises(SystemExit) as exc:
        main([str(chat), "--no-describe", "--out-dir", str(blocker / "sub")])
    assert str(blocker / "sub") in str(exc.value)


def test_out_is_for_a_single_folder(tmp_path):
    a, b = _voice_chat(tmp_path / "a"), _voice_chat(tmp_path / "b")
    with pytest.raises(SystemExit) as exc:
        main(["--dry-run", str(a), str(b), "--out", str(tmp_path / "x.md")])
    assert "--out-dir" in str(exc.value)


@pytest.fixture
def cuda_wheel(tmp_path, monkeypatch):
    """A site-packages folder with one CUDA DLL and a ctranslate2 package to copy it into. The
    brackets in the path are deliberate: glob must not read them as a character class."""
    import site
    packages = tmp_path / "Python [x64]" / "site-packages"
    dll = packages / "nvidia" / "cublas" / "bin" / "cublas64_12.dll"
    dll.parent.mkdir(parents=True)
    dll.write_bytes(b"dll")
    target = tmp_path / "ctranslate2"
    target.mkdir()
    # The real one loads every DLL in its folder, and Windows then refuses to replace those files.
    (target / "__init__.py").write_text("raise AssertionError('imported, so its DLLs are locked')")
    monkeypatch.delitem(sys.modules, "ctranslate2", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(site, "getsitepackages", lambda: [str(packages)])
    monkeypatch.setattr(site, "getusersitepackages", lambda: str(tmp_path / "nowhere"))
    return types.SimpleNamespace(dll=dll, target=target)


def test_setup_cuda_copies_the_dlls(cuda_wheel, capsys):
    assert main(["--setup-cuda-windows"]) == 0
    assert (cuda_wheel.target / "cublas64_12.dll").read_bytes() == b"dll"
    assert "Copied 1 CUDA DLLs" in capsys.readouterr().out


def test_setup_cuda_without_the_wheels_is_a_failure(cuda_wheel, capsys):
    cuda_wheel.dll.unlink()
    assert main(["--setup-cuda-windows"]) == 1
    out = capsys.readouterr().out
    assert "pip install nvidia-cublas-cu12 nvidia-cudnn-cu12" in out
    assert "Now run" not in out


def test_setup_cuda_reports_what_could_not_be_copied(cuda_wheel, monkeypatch, capsys):
    def denied(_src, _dst):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(whispergram.shutil, "copy2", denied)
    assert main(["--setup-cuda-windows"]) == 1
    out = capsys.readouterr().out
    assert "cublas64_12.dll" in out and "Permission denied" in out and "Now run" not in out


def test_setup_cuda_without_ctranslate2_is_a_failure(cuda_wheel, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "ctranslate2", None)
    assert main(["--setup-cuda-windows"]) == 1
    assert "ctranslate2" in capsys.readouterr().out


@pytest.mark.skipif(os.name != "nt", reason="os.add_dll_directory exists on Windows only")
def test_cuda_dll_folders_are_found_in_a_path_with_brackets(cuda_wheel, monkeypatch):
    added = []
    monkeypatch.setattr(whispergram.os, "add_dll_directory", added.append)
    whispergram._register_cuda_dll_dirs()
    assert str(cuda_wheel.dll.parent) in added


# --- finding and reading the export (v1.6.3) ---------------------------------------------
def test_brackets_in_the_folder_name(tmp_path, monkeypatch, capsys):
    """glob reads `Chats [old]` as a character class, so such a folder looked empty."""
    root = tmp_path / "Chats [old]"
    telegram, instagram = _voice_chat(root / "ChatExport"), root / "inbox" / "maria_1"
    _write_ig_thread(instagram)
    assert os.path.basename(find_json(str(telegram))) == "result.json"
    assert _has_export_json(str(telegram)) and _has_export_json(str(instagram))
    assert {(c["name"], c["voice"]) for c in _discover_chats(str(root))} == {
        ("Alex", 3), ("Марічка", 1)}
    out_dir = tmp_path / "all"
    assert _run_with(monkeypatch, _ScriptedModel(), telegram, instagram, "--out-dir", out_dir) == 0
    assert "skip" not in capsys.readouterr().out
    assert "text of a3.ogg" in (out_dir / "Alex.md").read_text(encoding="utf-8")
    assert "text of v.mp4" in (out_dir / "Марічка.md").read_text(encoding="utf-8")


_FULL_ACCOUNT = {"about": "Here is the data you requested.", "chats": {"about": "", "list": [
    {"name": "Alex", "type": "personal_chat", "id": 1, "messages": [
        {"id": 1, "type": "message", "date": "2026-06-20T10:00:00", "from": "Alex",
         "text": "hello"}]}]}}


@pytest.mark.parametrize("name, content, reason", [
    ("result.json", _FULL_ACCOUNT, "full account export"),
    ("package.json", {"name": "my-app", "version": "1.0.0"}, "package.json is not a chat export"),
    ("log.json", {"messages": [{"role": "user", "content": "hi"}]}, "not a chat export"),
])
def test_json_that_is_not_a_chat_is_skipped(tmp_path, capsys, name, content, reason):
    """It used to become an empty merged_chat.md with an OK line."""
    (tmp_path / name).write_text(json.dumps(content), encoding="utf-8")
    assert main(["--dry-run", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert f"skip {tmp_path}" in out and reason in out and "OK" not in out
    assert os.listdir(tmp_path) == [name]


def test_chat_is_found_next_to_other_json_files(tmp_path):
    """The picker lists the chat, so the run must read the same file, not the first one A-Z."""
    (tmp_path / "a_notes.json").write_text(json.dumps({"note": "mine"}))
    (tmp_path / "b_settings.json").write_text("{ // not strict JSON\n}")
    _write_export(tmp_path, "Alex", "hello")
    (tmp_path / "result.json").rename(tmp_path / "chat_alex.json")
    assert whispergram._chat_summary(str(tmp_path))["name"] == "Alex"
    out = tmp_path / "out.md"
    assert main(["--dry-run", str(tmp_path), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == "[2026-06-20 10:00] X: hello\n"


def test_damaged_result_json_is_not_replaced_by_another_file(tmp_path, capsys):
    """An older copy next to it must not silently stand in for the damaged export."""
    _write_export(tmp_path, "Alex", "old copy")
    (tmp_path / "result.json").rename(tmp_path / "copy_of_result.json")
    (tmp_path / "result.json").write_text('{"name": "Alex", "messages": [', encoding="utf-8")
    assert main(["--dry-run", str(tmp_path)]) == 1
    assert "FAILED" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.md"))


def _ig_page(folder, number, *messages, encoding="utf-8"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"message_{number}.json").write_text(json.dumps({
        "participants": [{"name": "A"}, {"name": "B"}], "title": "T", "messages": [
            {"sender_name": "A", "timestamp_ms": ms, "content": text} for ms, text in messages]}),
        encoding=encoding)


@pytest.mark.parametrize("damaged", [1, 2])
def test_damaged_instagram_page_is_reported(tmp_path, capsys, damaged):
    """One unreadable page used to vanish from the transcript behind an OK line and exit code 0."""
    thread = tmp_path / "thread"
    for number in (1, 2, 3):
        _ig_page(thread, number, (4000000 - number * 1000000, f"page {number}"))
    (thread / f"message_{damaged}.json").write_text('{"participants": [', encoding="utf-8")
    out = tmp_path / "out.md"
    assert main(["--dry-run", str(thread), "--out", str(out)]) == 1
    assert f"message_{damaged}.json" in capsys.readouterr().out
    pages = [line.rpartition(" ")[2] for line in out.read_text(encoding="utf-8").splitlines()]
    assert pages == [str(n) for n in (3, 2, 1) if n != damaged]     # the rest is still there


def test_instagram_page_with_a_bom(tmp_path):
    """The Telegram reader accepts a BOM; here the thread was taken for an empty Telegram chat."""
    _ig_page(tmp_path / "thread", 1, (1000, "hi"), encoding="utf-8-sig")
    out = tmp_path / "out.md"
    assert main(["--dry-run", str(tmp_path / "thread"), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").endswith("A: hi\n")


def test_instagram_messages_of_the_same_millisecond_keep_their_order(tmp_path):
    """The export lists the newest message first, so equal times have to be reversed as well."""
    _ig_page(tmp_path / "thread", 1, (2000, "third"), (1000, "second"), (1000, "first"))
    messages, _name = _normalize_instagram(str(tmp_path / "thread"))
    assert [m["text"] for m in messages] == ["first", "second", "third"]


def test_instagram_message_without_a_time_does_not_stop_the_thread(tmp_path):
    _ig_page(tmp_path / "thread", 1, (None, "undated"), (2000, "dated"))
    messages, _name = _normalize_instagram(str(tmp_path / "thread"))
    assert [m["text"] for m in messages] == ["undated", "dated"]


def _plain(text):
    return {"type": "plain", "text": text}


def test_rich_message_text_is_not_lost():
    """Telegram Desktop writes a message with headings, lists or tables as nested blocks under
    `rich_message` and leaves out `text`; such a message used to vanish from the transcript."""
    message = {"id": 1, "type": "message", "date": "2026-10-20T10:00:00", "from": "Alex",
               "rich_message": {"rtl": False, "part": False, "blocks": [
                   {"type": "heading", "level": 1, "text": _plain("Plan")},
                   {"type": "paragraph", "text": {"type": "concat", "text": [
                       _plain("Ship "), {"type": "bold", "text": _plain("v2")}, _plain(" on "),
                       {"type": "text_link", "href": "https://x.io", "text": _plain("Friday")}]}},
                   {"type": "divider"},
                   {"type": "list", "kind": "unordered", "items": [
                       {"task_state": "none", "content": "text", "text": _plain("test")},
                       {"task_state": "none", "content": "blocks", "blocks": [
                           {"type": "paragraph", "text": _plain("release")}]}]},
                   {"type": "table", "title": {"type": "empty"}, "rows": [
                       {"cells": [{"text": _plain("a")}, {"colspan": 1}, {"text": _plain("c")}]}]},
                   {"type": "photo", "photo_id": "7", "caption": {
                       "text": _plain("the board"), "credit": {"type": "empty"}}}]}}
    lines, stats = build_transcript([message], ".", fake_transcribe)
    assert lines == ["[2026-10-20 10:00] Alex: Plan\nShip v2 on Friday\ntest\nrelease\na |  | c\n"
                     "(photo)\nthe board"]
    assert stats["text"] == 1 and "empty" not in stats


def test_malformed_rich_message_never_crashes():
    for rich in (None, "text", 5, {}, {"blocks": None}, {"blocks": [None, 5, {"text": None}]}):
        assert extract_text({"rich_message": rich}) == ""


@pytest.mark.parametrize("content, marker", [
    ({"todo_list": {"title": "Groceries", "answers": []}}, "checklist"),
    ({"giveaway_information": {"quantity": 5}}, "giveaway"),
    ({"giveaway_results": {"winners_count": 5}}, "giveaway results"),
    ({"paid_stars_amount": 50}, "paid media"),
])
def test_newer_telegram_content_gets_a_marker(content, marker):
    """Without a marker the message was dropped, although the transcript promises no gaps."""
    message = {"type": "message", "date": "2026-10-20T10:00:00", "from": "A", "text": "", **content}
    lines, stats = build_transcript([message], ".", fake_transcribe)
    assert lines == [f"[2026-10-20 10:00] A ({marker})"] and "empty" not in stats


def test_reply_into_another_chat_quotes_nobody():
    """`reply_to_peer_id` says the id belongs to another chat; here it is some other message."""
    base = {"type": "message", "date": "2026-10-20T10:00:00", "text": "ok"}
    messages = [{**base, "id": 57, "from": "Bob", "text": "lunch?"},
                {**base, "id": 58, "from": "Al", "reply_to_message_id": 57},
                {**base, "id": 59, "from": "Al", "reply_to_message_id": 57,
                 "reply_to_peer_id": "channel123"}]
    lines, _ = build_transcript(messages, ".", fake_transcribe)
    assert lines[1:] == ['[2026-10-20 10:00] Al: ok | reply to Bob: "lunch?"',
                         "[2026-10-20 10:00] Al: ok"]


def test_reply_to_a_service_message():
    """In a forum group every message points at the service message that opened its topic: that is
    not a reply. A reply to any other service message names who caused it."""
    base = {"type": "message", "date": "2026-10-20T10:00:00", "from": "Al", "text": "ok"}
    messages = [
        {"id": 1, "type": "service", "actor": "Bob", "action": "topic_created", "title": "Work"},
        {"id": 2, "type": "service", "actor": "Bob", "action": "phone_call", "text": ""},
        {**base, "id": 3, "reply_to_message_id": 1}, {**base, "id": 4, "reply_to_message_id": 2}]
    lines, _ = build_transcript(messages, ".", fake_transcribe)
    assert lines == ["[2026-10-20 10:00] Al: ok",
                     '[2026-10-20 10:00] Al: ok | reply to Bob: "phone call"']


def test_paid_reaction_is_named():
    assert whispergram._format_reactions([{"type": "paid", "count": 5}]) == "[paid] x5"


def test_file_named_not_included_is_not_missing(tmp_path):
    """Only Telegram's placeholder means "not exported", not the words in a document's name."""
    present = tmp_path / "Batteries not included.pdf"
    present.write_bytes(b"x")
    assert is_missing_media(present.name, str(present)) is False
    for placeholder in ("(File not included. Change data exporting settings to download.)",
                        "(File exceeds maximum size. Change data exporting settings to download.)",
                        "(File unavailable, please try again later)"):
        assert is_missing_media(placeholder, str(tmp_path / placeholder)) is True


def test_animation_frames_are_picked_without_keeping_all_of_them(monkeypatch):
    """A one-minute GIF decodes to gigabytes when every frame is kept as an RGB image."""
    converted, closed = [], []

    class Frame:
        def __init__(self, number):
            self.number = number

        def to_image(self):
            converted.append(self.number)
            return f"image {self.number}"

    class Clip(_FakeContainer):
        def decode(self, video):
            return (Frame(i) for i in range(100))

        def __exit__(self, *_exc):
            closed.append(True)
            return False

    monkeypatch.setitem(sys.modules, "av", types.SimpleNamespace(open=lambda path: Clip([])))
    pil = types.ModuleType("PIL")
    pil.Image = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "PIL", pil)
    images = whispergram._extract_frames("clip.mp4", 6)
    assert images == [f"image {i}" for i in whispergram._sample_indices(100, 6)]
    assert len(converted) == 6 and closed


# --- progress (v1.6.3) -------------------------------------------------------------------
class _FakeBar:
    """Records what a tqdm bar would show."""

    def __init__(self, total, **options):
        self.n, self.total, self.options, self.label, self.closed = 0, total, options, "", False

    def set_postfix_str(self, label, refresh=True):
        self.label = label

    def update(self, n=1):
        self.n += n

    def close(self):
        self.closed = True


def _with_fake_bar(monkeypatch):
    bars = []

    def tqdm(**options):
        bars.append(_FakeBar(**options))
        return bars[-1]

    module = types.ModuleType("tqdm")
    module.tqdm = tqdm
    monkeypatch.setitem(sys.modules, "tqdm", module)
    return bars


def test_progress_bar_counts_finished_items(tmp_path, monkeypatch):
    """It used to show 100% for the whole time the last (or only) file was being transcribed."""
    export, seen = tmp_path / "ChatExport", []
    _build_rich_export(export)
    bars = _with_fake_bar(monkeypatch)

    def note(path):
        seen.append((bars[0].n, bars[0].label == os.path.basename(path)))
        return "x"

    _inject_fake_models(monkeypatch, [], [])
    monkeypatch.setattr(whispergram, "make_transcriber", lambda *a, **k: note)
    monkeypatch.setattr(whispergram, "make_hq_describer", lambda *a, **k: note)
    assert main(["--audio-files", "--video-files", str(export)]) == 0
    assert seen == [(i, True) for i in range(7)]           # all three model-call sites
    assert (bars[0].n, bars[0].total, bars[0].closed) == (7, 7, True)
    assert bars[0].options["ascii"] is True                # console output is ASCII only


def test_progress_bar_is_closed_when_a_folder_fails(tmp_path, monkeypatch):
    bars = _with_fake_bar(monkeypatch)

    def broken(_path):
        raise MemoryError("out of memory")

    monkeypatch.setattr(whispergram, "load_model", lambda *a, **k: object())
    monkeypatch.setattr(whispergram, "make_transcriber", lambda *a, **k: broken)
    assert main([str(_voice_chat(tmp_path / "chat")), "--no-describe"]) == 1
    assert bars[0].closed


def test_progress_without_tqdm_prints_each_item(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "tqdm", None)
    assert _run_with(monkeypatch, _ScriptedModel(), _voice_chat(tmp_path / "chat", notes=2)) == 0
    out = capsys.readouterr().out
    assert "[1/2] a1.ogg" in out and "[2/2] a2.ogg" in out


# --- writing the transcript (v1.6.3) -----------------------------------------------------
@pytest.mark.parametrize("where", ["default", "out-dir", "out"])
def test_dry_run_never_replaces_a_finished_transcript(tmp_path, monkeypatch, where):
    chat = _voice_chat(tmp_path / "chat")
    finished, argv = {
        "default": (chat / "merged_chat.md", []),
        "out-dir": (tmp_path / "all" / "Alex.md", ["--out-dir", str(tmp_path / "all")]),
        "out": (tmp_path / "alex.md", ["--out", str(tmp_path / "alex.md")]),
    }[where]
    assert _run_with(monkeypatch, _ScriptedModel(), chat, "--no-cache", *argv) == 0
    before = finished.read_bytes()

    assert main(["--dry-run", str(chat), *argv]) == 0
    assert finished.read_bytes() == before and b"text of a1.ogg" in before
    preview = finished.with_name(finished.stem + ".dry-run.md")
    assert "[dry-run - not transcribed]" in preview.read_text(encoding="utf-8")


def test_dry_run_leaves_only_its_own_file(tmp_path):
    chat = _voice_chat(tmp_path / "chat")
    assert main(["--dry-run", str(chat)]) == 0
    assert [f.name for f in chat.glob("*.md")] == ["merged_chat.dry-run.md"]


def test_dry_run_with_out_reuses_an_empty_file_or_an_older_preview(tmp_path):
    chat, out = _voice_chat(tmp_path / "chat"), tmp_path / "preview.md"
    out.write_text("")                                     # e.g. made by mktemp
    for _ in range(2):
        assert main(["--dry-run", str(chat), "--out", str(out)]) == 0
        assert "[dry-run - not transcribed]" in out.read_text(encoding="utf-8")
    assert len(list(tmp_path.glob("*.md"))) == 1


def test_transcript_that_mentions_a_dry_run_is_no_preview(tmp_path):
    """Somebody can write about this tool in a chat; only a placeholder where a result belongs
    makes a file a preview."""
    chat, out = _voice_chat(tmp_path / "chat"), tmp_path / "alex.md"
    finished = ("[2026-06-20 10:01] Alex (voice 5s): text of a1.ogg\n"
                "[2026-06-20 10:02] Bob: mine only says [dry-run - not transcribed]\n")
    out.write_text(finished, encoding="utf-8")
    assert main(["--dry-run", str(chat), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == finished


def test_full_disk_does_not_destroy_the_finished_transcript(tmp_path, monkeypatch, capsys):
    chat, real_open = _voice_chat(tmp_path / "chat"), open
    _run_with(monkeypatch, _ScriptedModel(), chat)
    before = _merged(chat)

    def full_disk(file, mode="r", *args, **kw):
        handle = real_open(file, mode, *args, **kw)        # opening for writing empties the file
        if "w" in mode and str(file).endswith(".md"):
            handle.close()
            raise OSError(28, "No space left on device")
        return handle

    with monkeypatch.context() as patched:
        patched.setattr("builtins.open", full_disk)
        assert _run_with(monkeypatch, _ScriptedModel(), chat) == 1
    assert "No space left on device" in capsys.readouterr().out
    assert _merged(chat) == before
    assert [f.name for f in chat.glob("*.md")] == ["merged_chat.md"]


def test_text_that_does_not_fit_leaves_the_old_transcript(tmp_path, monkeypatch):
    """The disk fills up in the middle of the text: that must not be tried again in place."""
    real_open, out = open, tmp_path / "merged_chat.md"
    out.write_text("old")

    class Full:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self.close()

        def close(self):
            self.handle.close()

        def write(self, text):
            self.handle.write(text[:2])
            raise OSError(errno.EINVAL, "for example a disk quota on Windows")

    with monkeypatch.context() as patched:
        patched.setattr("builtins.open", lambda *a, **k: Full(real_open(*a, **k)))
        with pytest.raises(OSError):
            whispergram._write_output(str(out), "new\n")
    assert out.read_text() == "old" and os.listdir(tmp_path) == ["merged_chat.md"]


@pytest.mark.parametrize("error", [
    OSError(errno.ENAMETOOLONG, "File name too long"),     # 255 bytes are 127 Cyrillic letters
    FileNotFoundError(errno.ENOENT, "No such file or directory"),  # Windows: a path of 260
    OSError(errno.EINVAL, "Invalid argument"),             # Windows: a name of 255
])
def test_transcript_whose_temporary_name_is_too_long(tmp_path, monkeypatch, error):
    """The temporary file has the longer name. Where only that one does not fit, the transcript was
    lost after the whole transcription, on every run; 1.6.2 could write it."""
    real_open, out = open, tmp_path / "merged_chat.md"

    def limited(file, *args, **kw):
        if "whispergram-tmp" in str(file):
            raise error
        return real_open(file, *args, **kw)

    with monkeypatch.context() as patched:
        patched.setattr("builtins.open", limited)
        for text in ("first\n", "second\n"):
            whispergram._write_output(str(out), text)
    assert out.read_text(encoding="utf-8") == "second\n"


def test_temporary_transcript_held_by_a_scanner(tmp_path, monkeypatch):
    """Windows: a virus scanner or a sync client can hold the new file for a moment, at any step."""
    real_open, out, opened = open, tmp_path / "merged_chat.md", []

    def held(file, *args, **kw):
        if "whispergram-tmp" in str(file):
            opened.append(file)
            if len(opened) == 2:
                raise PermissionError(errno.EACCES, "The file is being used by another process")
        return real_open(file, *args, **kw)

    out.write_text("old")
    with monkeypatch.context() as patched:
        patched.setattr("builtins.open", held)
        whispergram._write_output(str(out), "new\n")
    assert out.read_text(encoding="utf-8") == "new\n" and os.listdir(tmp_path) == [out.name]


def test_temporary_transcript_gets_its_mode_before_the_text(tmp_path, monkeypatch):
    """A transcript that only its owner may read must not be open to others while it is replaced, or
    for good when the run is killed at that moment."""
    out, sizes = tmp_path / "merged_chat.md", []
    out.write_text("old")
    monkeypatch.setattr(whispergram.shutil, "copymode",
                        lambda _src, dst: sizes.append(os.path.getsize(dst)))
    whispergram._write_output(str(out), "new\n")
    assert sizes == [0] and out.read_text(encoding="utf-8") == "new\n"


@pytest.mark.parametrize("allowed", [True, False])
def test_transcript_stays_with_its_owner(tmp_path, monkeypatch, allowed):
    """A new file belongs to whoever runs the tool: a cron job of root would take the transcript
    from its user. Where the owner cannot be passed on, the old file is written in place."""
    out, given = tmp_path / "merged_chat.md", []
    out.write_text("old")
    before = os.stat(out)

    def chown(path, uid, gid):
        given.append((uid, gid, os.path.getsize(path)))
        if not allowed:
            raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(whispergram.os, "chown", chown, raising=False)     # Windows has none
    whispergram._write_output(str(out), "new\n")
    assert given == [(before.st_uid, before.st_gid, 0)]    # before the text is in it
    assert out.read_text(encoding="utf-8") == "new\n"
    assert os.path.samestat(before, os.stat(out)) is not allowed


def test_transcript_with_a_second_name_is_written_in_place(tmp_path):
    """A hard link, for example in a notes folder, would show the old text for ever."""
    out, link = tmp_path / "merged_chat.md", tmp_path / "notes.md"
    out.write_text("old")
    os.link(out, link)
    whispergram._write_output(str(out), "new\n")
    assert link.read_text(encoding="utf-8") == "new\n"


def test_transcript_open_in_another_program_is_still_updated(tmp_path, monkeypatch):
    """Windows refuses to swap a file that a viewer has open, but it can still be written to."""
    def locked(_src, _dst):
        raise PermissionError(13, "Access is denied")

    out = tmp_path / "merged_chat.md"
    out.write_text("old")
    monkeypatch.setattr(whispergram.os, "replace", locked)
    whispergram._write_output(str(out), "new\n")
    assert out.read_text(encoding="utf-8") == "new\n"
    assert os.listdir(tmp_path) == ["merged_chat.md"]


@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root ignores file modes")
def test_read_only_transcript_stays_protected(tmp_path):
    out = tmp_path / "merged_chat.md"
    out.write_text("corrected by hand")
    out.chmod(0o444)
    try:
        with pytest.raises(PermissionError):
            whispergram._write_output(str(out), "new\n")
        assert out.read_text(encoding="utf-8") == "corrected by hand"
        assert os.listdir(tmp_path) == ["merged_chat.md"]
    finally:
        out.chmod(0o644)


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes and links")
def test_rewritten_transcript_keeps_its_mode_and_link(tmp_path):
    real, link = tmp_path / "private.md", tmp_path / "merged_chat.md"
    real.write_text("old")
    real.chmod(0o600)
    link.symlink_to(real)
    whispergram._write_output(str(link), "new\n")
    assert link.is_symlink() and real.read_text(encoding="utf-8") == "new\n"
    assert real.stat().st_mode & 0o777 == 0o600


def test_output_to_a_device_is_written_directly():
    whispergram._write_output(os.devnull, "text\n")        # e.g. --out /dev/stdout


def test_broken_emoji_does_not_cost_the_transcript(tmp_path):
    """Half a surrogate pair cannot be encoded as UTF-8; it used to fail the whole folder."""
    (tmp_path / "result.json").write_text(json.dumps({"name": "X", "messages": [
        {"type": "message", "date": "2026-06-20T10:00:00", "from": "A", "text": "hi \ud83d"}]}))
    out = tmp_path / "out.md"
    assert main(["--dry-run", str(tmp_path), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == "[2026-06-20 10:00] A: hi ?\n"


def test_name_that_cannot_be_printed_does_not_fail_the_folder(tmp_path, capsys):
    page = {"title": "Sam \ud83d", "participants": [], "messages": [
        {"sender_name": "Sam", "timestamp_ms": 1000, "content": "hi"}]}
    (tmp_path / "message_1.json").write_text(json.dumps(page))
    assert main(["--dry-run", str(tmp_path)]) == 0
    assert r"Sam \ud83d (1 items)" in capsys.readouterr().out


def test_bad_output_folder_shows_before_the_work(tmp_path, monkeypatch):
    chat, blocker, model = _voice_chat(tmp_path / "chat"), tmp_path / "file", _ScriptedModel()
    blocker.write_text("not a folder")
    assert _run_with(monkeypatch, model, chat, "--out", blocker / "sub" / "out.md") == 1
    assert model.calls == []


@pytest.mark.parametrize("name", ["tab\there", "line\nbreak", "a/b:c", "half an emoji \ud83d"])
def test_safe_name_can_be_created(tmp_path, name):
    (tmp_path / f"{_safe_name(name)}.md").write_text("x")
    assert len(os.listdir(tmp_path)) == 1
    _safe_name(name).encode("utf-8")                       # what Linux and macOS ask of a name


# --- the picker and the terminal (v1.6.3) ------------------------------------------------
def _answers(monkeypatch, *answers):
    """Feed the picker's prompts; returns the prompts that were shown."""
    queue, prompts = iter(answers), []

    def ask(prompt=""):
        prompts.append(prompt)
        return next(queue)

    monkeypatch.setattr("builtins.input", ask)
    return prompts


@pytest.mark.parametrize("quote", ['"', "'"])
def test_menu_output_folder_pasted_with_quotes(tmp_path, monkeypatch, quote):
    """Explorer's "Copy as path" adds the quotes; they are not part of the folder name."""
    _write_tg_chat(tmp_path / "in" / "tg", "Alex")
    out = tmp_path / "My Transcripts"
    _answers(monkeypatch, "all", "2", f"{quote}{out}{quote}", "")
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(True))
    assert main(["--dry-run", str(tmp_path / "in")]) == 0
    assert len(list(out.glob("*.md"))) == 1


def test_menu_asks_again_for_an_unusable_output_folder(tmp_path, monkeypatch, capsys):
    _write_tg_chat(tmp_path / "tg", "Alex")
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    out = tmp_path / "out"
    prompts = _answers(monkeypatch, "all", "2", str(blocker / "sub"), "a\0b", str(out), "")
    _dirs, args = run_menu(_parse_args(["--menu", str(tmp_path)]))
    assert args.out_dir == str(out) and out.is_dir()
    assert sum("Output folder" in p for p in prompts) == 3
    assert str(blocker / "sub") in capsys.readouterr().out


def test_menu_output_folder_expands_home(tmp_path, monkeypatch):
    _write_tg_chat(tmp_path / "tg", "Alex")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    _answers(monkeypatch, "all", "2", "~/chats", "")
    _dirs, args = run_menu(_parse_args(["--menu", str(tmp_path)]))
    assert os.path.samefile(args.out_dir, tmp_path / "home" / "chats")


def test_menu_asks_again_for_an_unknown_preset(tmp_path, monkeypatch):
    """`q` used to start preset 1, the most expensive one."""
    _write_tg_chat(tmp_path / "tg", "Alex")
    _answers(monkeypatch, "all", "q", "9", "2", str(tmp_path / "out"), "")
    _dirs, args = run_menu(_parse_args(["--menu", str(tmp_path)]))
    assert args.no_describe is True and args.ocr is False  # preset 2


def test_menu_custom_preset(tmp_path, monkeypatch):
    monkeypatch.setattr(whispergram, "_ocr_available", lambda: True)
    _write_tg_chat(tmp_path / "tg", "Alex")
    # describe: yes, high quality: no, videos: default (yes), OCR: yes, OCR languages, folder, go
    _answers(monkeypatch, "all", "3", "y", "n", "", "y", "1,2", str(tmp_path / "out"), "")
    _dirs, args = run_menu(_parse_args(["--menu", str(tmp_path)]))
    assert (args.no_describe, args.describe_hq, args.video_files) == (False, False, True)
    assert args.ocr and args.ocr_lang == "eng+ukr"


@pytest.mark.parametrize("preset", [["1"], ["3", "n", "n", "y"]])
def test_menu_without_ocr_packages_goes_on_without_ocr(tmp_path, monkeypatch, capsys, preset):
    """The recommended preset must work on a plain `pip install whispergram`: it used to load the
    Whisper model and then stop."""
    monkeypatch.setattr(whispergram, "_ocr_available", lambda: False)
    _write_tg_chat(tmp_path / "tg", "Alex")
    prompts = _answers(monkeypatch, "all", *preset, str(tmp_path / "out"), "")
    _dirs, args = run_menu(_parse_args(["--menu", str(tmp_path)]))
    assert args.ocr is False
    assert "whispergram[ocr]" in capsys.readouterr().out
    assert not any("ukr+rus+eng" in p for p in prompts)    # and does not ask for languages


def test_recommended_preset_on_a_core_install(tmp_path, monkeypatch):
    """Every answer left at its default, no optional extra installed: voice is transcribed, photos
    stay plain markers, and nothing stops the run."""
    for package in ("torch", "transformers", "pytesseract"):
        monkeypatch.setitem(sys.modules, package, None)
    _voice_chat(tmp_path / "voice", notes=1, name="Voice")
    _photo_chat(tmp_path / "photo")
    _answers(monkeypatch, "", "", "", "")
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(True))
    monkeypatch.setattr(whispergram, "load_model", lambda *a, **k: _ScriptedModel())
    assert main([str(tmp_path)]) == 0
    texts = {f.name: f.read_text(encoding="utf-8") for f in (tmp_path / "transcripts").iterdir()}
    assert texts == {"Voice.md": "[2026-06-20 10:01] Voice (voice 5s): text of a1.ogg\n",
                     "Alex.md": "[2026-06-20 10:00] A (photo)\n"}


@pytest.mark.parametrize("argv", [[], ["--menu"]])
def test_out_with_the_picker_is_refused_before_the_questions(tmp_path, monkeypatch, argv):
    """The picker always sets an output folder, so this could only fail - after all the prompts."""
    _write_tg_chat(tmp_path / "tg", "Alex")
    prompts = _answers(monkeypatch)
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(True))
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path), "--out", str(tmp_path / "x.md"), *argv])
    assert "mutually exclusive" in str(exc.value) and prompts == []


def test_redirected_output_runs_directly(tmp_path, monkeypatch):
    """`whispergram > run.log`: the prompts would go to the log while the process waits."""
    monkeypatch.setattr(whispergram, "_stdout_isatty", lambda: False)
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(True))
    prompts, chat = _answers(monkeypatch), _voice_chat(tmp_path / "chat")
    monkeypatch.setattr(whispergram, "load_model", lambda *a, **k: _ScriptedModel())
    monkeypatch.setattr(whispergram, "_hq_available", lambda: False)
    monkeypatch.setattr(whispergram, "make_describer", lambda *a, **k: None)
    assert main([str(chat)]) == 0
    assert prompts == [] and len(_merged(chat)) == 3
    with pytest.raises(SystemExit) as exc:                 # a parent folder gets the hint instead
        main([str(tmp_path)])
    assert "--menu" in str(exc.value)


def test_null_device_is_no_terminal():
    """`whispergram > NUL`: Windows calls its null device a terminal, so the picker opened and
    waited for answers to prompts that nobody could see."""
    code = "import sys, whispergram; sys.exit(whispergram._stdout_isatty())"
    root = os.path.join(os.path.dirname(__file__), "..")
    done = subprocess.run([sys.executable, "-B", "-c", code], cwd=root, stdout=subprocess.DEVNULL)
    assert done.returncode == 0


def test_explicit_menu_works_with_redirected_output(tmp_path, monkeypatch):
    monkeypatch.setattr(whispergram, "_stdout_isatty", lambda: False)
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(True))
    _write_tg_chat(tmp_path / "tg", "Alex")
    prompts = _answers(monkeypatch, "all", "2", str(tmp_path / "out"), "")
    assert main(["--menu", "--dry-run", str(tmp_path)]) == 0
    assert len(prompts) == 4


def test_menu_flag_without_a_terminal(tmp_path, monkeypatch):
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(False))
    with pytest.raises(SystemExit) as exc:
        main(["--menu", str(tmp_path)])
    assert "interactive terminal" in str(exc.value)


@pytest.mark.parametrize("cancel", [KeyboardInterrupt, EOFError])
def test_cancelled_menu_writes_nothing(tmp_path, monkeypatch, capsys, cancel):
    chat = _voice_chat(tmp_path / "chat")
    before = sorted(os.listdir(chat))

    def ask(_prompt=""):
        raise cancel

    monkeypatch.setattr("builtins.input", ask)
    monkeypatch.setattr(whispergram, "load_model", _no_model)
    monkeypatch.setattr(whispergram.sys, "stdin", _FakeStdin(True))
    assert main([str(chat)]) == 0
    assert "Cancelled" in capsys.readouterr().out and sorted(os.listdir(chat)) == before


def test_huge_menu_range_is_cut_to_the_list(monkeypatch):
    """A slip such as `2-20260620` built a set of all those numbers, until memory ran out."""
    def small_range(start, stop):
        assert stop <= 4
        return range(start, stop)

    monkeypatch.setattr(whispergram, "range", small_range, raising=False)
    assert _parse_selection("2-20260620", 3) == [2, 3]


# --- metadata -----------------------------------------------------------------------------
def test_version_is_semver():
    parts = __version__.split(".")
    assert len(parts) == 3 and all(p.isdigit() for p in parts)


def _repo_file(*parts):
    with open(os.path.join(os.path.dirname(__file__), "..", *parts), encoding="utf-8") as fh:
        return fh.read()


def test_version_matches_pyproject():
    """__version__ and pyproject's version must stay in lockstep (the publish workflow + build
    rely on it)."""
    match = re.search(r'^version = "([^"]+)"', _repo_file("pyproject.toml"), re.MULTILINE)
    assert match and match.group(1) == __version__


def test_declared_minimums_fit_the_code():
    """A string license needs setuptools 77.0.3, --batch-size needs faster-whisper 1.1."""
    pyproject = _repo_file("pyproject.toml")
    assert 'license = "MIT"' in pyproject and '"setuptools>=77.0.3"' in pyproject
    assert '"faster-whisper>=1.1"' in pyproject
    assert "faster-whisper>=1.1" in _repo_file("requirements.txt").splitlines()
    assert re.search(r'^dev = \["pytest[^]]*"ruff"', pyproject, re.MULTILINE)


def test_ci_runs_every_python_version_the_package_advertises():
    classifiers = re.findall(r'"Programming Language :: Python :: (3\.\d+)"',
                             _repo_file("pyproject.toml"))
    matrix = re.search(r"python-version: \[(.+)\]", _repo_file(".github", "workflows", "ci.yml"))
    assert classifiers == re.findall(r'"([^"]+)"', matrix.group(1))
    assert classifiers[0] == "3.9" and classifiers[-1] == "3.14"


@pytest.mark.skipif(sys.version_info < (3, 11), reason="the workflow runs on 3.12 (tomllib)")
def test_publish_guard_reads_the_version_that_is_built():
    """The wheel is labelled with pyproject's version, so the tag must match that one as well as
    __version__. Run the two commands of the guard as the workflow does."""
    workflow = _repo_file(".github", "workflows", "publish.yml")
    commands = re.findall(r'^ +(\w+)=\$\(python -c "(.+)"\)$', workflow, re.MULTILINE)
    assert len(commands) == 2
    for variable, command in commands:
        done = subprocess.run([sys.executable, "-c", command.replace('\\"', '"')],
                              cwd=os.path.join(os.path.dirname(__file__), ".."),
                              capture_output=True, text=True, check=True)
        assert done.stdout.strip() == __version__
        assert f'test "$TAG" = "${variable}"' in workflow


def test_private_files_are_ignored_by_git():
    """The resume cache and everything written next to it hold transcripts."""
    rules = _repo_file(".gitignore").splitlines()
    assert ".whispergram_cache.json*" in rules and "merged_*.md" in rules
