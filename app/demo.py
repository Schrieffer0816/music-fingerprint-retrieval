"""Local Gradio demo for full-recording MusicNet retrieval."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from html import escape
import sys
import tempfile
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402

from src.audio_io import load_mono_audio, skip_leading_silence  # noqa: E402
from src.full_recording_search import (  # noqa: E402
    DEFAULT_INDEX,
    DEFAULT_MANIFEST,
    MIN_QUERY_SECONDS,
    SAMPLE_RATE,
    iter_search_samples_top_k,
    load_reference_index,
    read_matched_audio,
)
from src.media_io import (  # noqa: E402
    AUDIO_SUFFIXES,
    SUPPORTED_SUFFIXES,
    VIDEO_SUFFIXES,
    find_ffmpeg,
    prepare_query_audio,
)

ACCEPTANCE_THRESHOLD = 0.265
EVALUATED_QUERY_SECONDS = 30.0
QUERY_DURATION_TOLERANCE = 0.05
CANON_INDEX = DEFAULT_INDEX.with_name("musicnet_canon_demo_full_features_v1.csv")
CANON_MANIFEST = ROOT / "data/manifests/musicnet_canon_demo_full_v1.csv"
CANON_AUDIO_ROOT = ROOT / "data/raw"
SEGMENT_SECONDS = 30
RESULT_CARD_CSS = """
.result-card {
    margin-bottom: 12px;
}
.result-match-row {
    align-items: center !important;
}
.match-score {
    font-size: 1.2rem;
    font-weight: 700;
    line-height: 1.4;
}
.score-below { color: #15803d; }
.score-above { color: #b45309; }
.score-unchecked { color: var(--body-text-color); }
.score-status { font-size: 0.85rem; font-weight: 600; }
"""


def format_decision(matches, threshold_enabled, query_format_checked=True):
    """Apply the validation threshold only to a 30-second Top-1 result."""
    if not threshold_enabled:
        return (
            "### Top-1 assessment: Threshold not applied\n\n"
            "This reference library has not been checked against the 0.265 threshold. "
            "The Top-5 list below is for listening and comparison only."
        ), False

    top_match = matches[0]
    if abs(top_match.query_seconds - EVALUATED_QUERY_SECONDS) > QUERY_DURATION_TOLERANCE:
        return (
            "### Top-1 assessment: Threshold not applied\n\n"
            f"This query is {top_match.query_seconds:.2f} seconds long. "
            "The 0.265 rule was checked only with 30-second queries. "
            "The Top-5 list below is for listening and comparison only."
        ), False

    format_note = (
        "\n\n**Format note:** The 0.265 threshold was validated only with WAV queries. "
        "For this file format, the decision is exploratory and has not been validated."
        if not query_format_checked else ""
    )
    if top_match.score <= ACCEPTANCE_THRESHOLD:
        return (
            "### Top-1 assessment: Possible match\n\n"
            f"Top-1: **{top_match.composer} — {top_match.composition} — {top_match.movement}** "
            f"(distance {top_match.score:.6f} ≤ {ACCEPTANCE_THRESHOLD:.3f}). "
            "This is a screening result, not proof of the same work."
            + format_note
        ), True
    return (
        "### Top-1 assessment: No reliable match found\n\n"
        f"The Top-1 distance is {top_match.score:.6f}, above the "
        f"{ACCEPTANCE_THRESHOLD:.3f} threshold. "
        "The Top-5 list below is still available for listening and comparison."
        + format_note
    ), True


def format_match(rank, match, show_threshold_marker):
    score_class = "score-unchecked"
    status = ""
    if show_threshold_marker:
        if match.score <= ACCEPTANCE_THRESHOLD:
            score_class = "score-below"
            status = f"<span class='score-status'>≤ {ACCEPTANCE_THRESHOLD:.3f}</span>"
        else:
            score_class = "score-above"
            status = f"<span class='score-status'>&gt; {ACCEPTANCE_THRESHOLD:.3f}</span>"
    return (
        f"<h3>Rank {rank}: {escape(match.composer)} — {escape(match.composition)} "
        f"— {escape(match.movement)}</h3>"
        f"<p>Reference ID: <code>{escape(str(match.musicnet_id))}</code><br>"
        f"Matched interval in reference recording: <strong>{match.start_seconds:.2f}–{match.end_seconds:.2f} s</strong></p>"
        f"<p class='match-score {score_class}'>Distance: {match.score:.6f} {status}</p>"
    )


def split_query_segments(samples, sample_rate):
    """Split a query into 30-second parts; keep a tail only if it is at least 5 seconds."""
    if len(samples) < round(MIN_QUERY_SECONDS * sample_rate):
        raise ValueError("Please upload at least 5 seconds of audio")

    segment_samples = SEGMENT_SECONDS * sample_rate
    full_count = len(samples) // segment_samples
    segments = []
    for index in range(full_count):
        start = index * segment_samples
        end = start + segment_samples
        segments.append((start / sample_rate, end / sample_rate, samples[start:end]))

    tail_start = full_count * segment_samples
    if len(samples) - tail_start >= round(MIN_QUERY_SECONDS * sample_rate):
        segments.append((tail_start / sample_rate, len(samples) / sample_rate, samples[tail_start:]))
    return segments


def format_query_time(seconds):
    if abs(seconds - round(seconds)) < 0.05:
        minutes, remaining = divmod(round(seconds), 60)
        return f"{minutes:02d}:{remaining:02d}"
    minutes, remaining = divmod(seconds, 60)
    return f"{int(minutes):02d}:{remaining:04.1f}"


def build_demo(reference_rows, workers, threshold_enabled):
    ffmpeg_available = find_ffmpeg() is not None

    def preview_query(query_file_path):
        if not query_file_path:
            return gr.update(value=None, visible=False), gr.update(value=None, visible=False)
        suffix = Path(query_file_path).suffix.lower()
        if suffix in AUDIO_SUFFIXES:
            return gr.update(value=query_file_path, visible=True), gr.update(value=None, visible=False)
        if suffix in VIDEO_SUFFIXES:
            return gr.update(value=None, visible=False), gr.update(value=query_file_path, visible=True)
        raise gr.Error("Unsupported file type. Please upload WAV, MP3, FLAC, OGG, M4A, or MP4.")

    def display_segment(segment):
        clip_audio = gr.update(
            value=(SAMPLE_RATE, segment["samples"]), visible=True, playback_position=0,
            label=f"From your uploaded file · {segment['label']}",
        )
        if segment["error"]:
            return [clip_audio, f"### Search failed\n\n{segment['error']}"] + [
                item for _ in range(5)
                for item in (None, gr.update(value=None, playback_position=0))
            ]

        matches = segment["matches"]
        decision, show_threshold_marker = format_decision(
            matches, threshold_enabled, query_format_checked=segment["wav_source"]
        )
        results = []
        for rank, match in enumerate(matches, start=1):
            results.extend([
                format_match(rank, match, show_threshold_marker),
                gr.update(value=read_matched_audio(match), playback_position=0),
            ])
        return [clip_audio, decision] + results + [None] * (10 - len(results))

    def select_segment(index, segments):
        if index is None or not segments:
            return clear_display()
        return display_segment(segments[int(index)])

    def retrieve(query_file_path, skip_silence):
        if not query_file_path:
            raise gr.Error("Please upload one audio file or MP4 video.")

        yield [gr.skip(), gr.skip(), gr.skip(), "Preparing query audio..."] + [gr.skip()] * 12
        try:
            with tempfile.TemporaryDirectory(prefix="music-fingerprint-query-") as temp_dir:
                query_path, wav_source = prepare_query_audio(query_file_path, temp_dir)
                samples, sample_rate = load_mono_audio(query_path, SAMPLE_RATE)
                skipped_seconds = 0.0
                if skip_silence:
                    samples, skipped_seconds = skip_leading_silence(samples, sample_rate)
                clips = split_query_segments(samples, sample_rate)
                total = len(clips)
                dropped_seconds = len(samples) / sample_rate - clips[-1][1]
                silence_note = (
                    f"Skipped {skipped_seconds:.2f} s of leading silence. "
                    "Query times refer to the original uploaded file.\n\n"
                    if skip_silence else ""
                )
                segments = []
                pool_context = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext(None)
                with pool_context as pool:
                    for index, (start, end, clip) in enumerate(clips):
                        yield [gr.skip(), gr.skip(), gr.skip(),
                               silence_note + f"Segment {index + 1}/{total}: preparing features..."] + [gr.skip()] * 12
                        label = (
                            f"Segment {index + 1}: "
                            f"{format_query_time(start + skipped_seconds)}–{format_query_time(end + skipped_seconds)}"
                        )
                        segment = {
                            "label": label,
                            "samples": clip,
                            "wav_source": wav_source,
                            "matches": [],
                            "error": None,
                        }
                        try:
                            last_update = monotonic()
                            for completed, reference_total, matches in iter_search_samples_top_k(
                                clip, sample_rate, reference_rows, workers=workers,
                                top_k=min(5, len(reference_rows)), pool=pool,
                            ):
                                if matches is not None:
                                    segment["matches"] = matches
                                elif completed == reference_total or monotonic() - last_update >= 0.5:
                                    percent = round(100 * completed / reference_total)
                                    status = (
                                        f"Segment {index + 1}/{total}: "
                                        f"{completed}/{reference_total} references ({percent}%)"
                                    )
                                    if completed == reference_total:
                                        status += " — locating Top-5 excerpts..."
                                    yield [gr.skip(), gr.skip(), gr.skip(), silence_note + status] + [gr.skip()] * 12
                                    last_update = monotonic()
                        except (ValueError, RuntimeError, OSError) as error:
                            segment["error"] = str(error)
                        segments.append(segment)

                        choices = [(item["label"], str(number)) for number, item in enumerate(segments)]
                        status = f"Completed {index + 1}/{total} segments."
                        if index + 1 == total:
                            status = f"Search finished: {total} segment(s)."
                            if dropped_seconds > 0.05:
                                status += f" Skipped a {dropped_seconds:.1f}-second tail shorter than 5 seconds."
                        if index == 0:
                            selector = gr.update(choices=choices, value="0")
                            display = display_segment(segment)
                            show_results = gr.update(visible=True)
                        else:
                            selector = gr.update(choices=choices)
                            display = [gr.skip()] * 12
                            show_results = gr.skip()
                        yield [segments.copy(), show_results, selector, silence_note + status] + display
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from error

    def clear_display():
        return [gr.update(value=None, playback_position=0), None] + [
            item for _ in range(5)
            for item in (None, gr.update(value=None, playback_position=0))
        ]

    def clear_results():
        return [[], gr.update(visible=False), gr.update(choices=[], value=None), None] + clear_display()

    with gr.Blocks(title="Music Fingerprint Retrieval Demo") as demo:
        gr.Markdown("# Cross-Instrument Music Fingerprint Retrieval")
        gr.Markdown(
            "Upload one audio or video file (at least 5 seconds). Audio longer than 30 seconds "
            "is searched in consecutive 30-second segments. Select a segment to hear its "
            "Top-5 matches. For video, retrieval uses only the audio track."
        )
        query_file = gr.File(
            file_count="single",
            file_types=sorted(SUPPORTED_SUFFIXES),
            type="filepath",
            label="Query file — WAV, MP3, FLAC, OGG, M4A, or MP4",
        )
        with gr.Accordion("Uploaded file preview", open=False):
            query_audio = gr.Audio(label="Original query audio", interactive=False, visible=False)
            query_video = gr.Video(
                format=None,
                include_audio=True,
                label="Original query video",
                interactive=False,
                visible=False,
            )
        skip_silence = gr.Checkbox(
            label="Skip leading silence", value=False,
            info="Start near the first sustained sound, keeping a short lead-in. Query times stay relative to the original file.",
        )
        search_button = gr.Button("Search", variant="primary")
        search_status = gr.Markdown()
        if not ffmpeg_available:
            gr.Markdown(
                "WAV queries are available now. To enable MP3, FLAC, OGG, M4A, and MP4, "
                "install the project dependencies with `python -m pip install -r requirements.txt`. "
                "If FFmpeg is still unavailable, install it on your computer and restart the demo."
            )
        segment_state = gr.State([])
        with gr.Column(visible=False) as results_panel:
            gr.Markdown("## Your query segment")
            segment_choice = gr.Dropdown(
                label="Select a query segment", choices=[], interactive=True,
            )
            segment_audio = gr.Audio(
                label="From your uploaded file", interactive=False,
            )
            gr.Markdown("---\n\n## Reference matches")
            decision_output = gr.Markdown()
            threshold_note = (
                f"A full 30-second segment uses the provisional {ACCEPTANCE_THRESHOLD:.3f} "
                "threshold, validated only with WAV queries. "
                if threshold_enabled else
                "This library has no checked threshold. "
            )
            gr.Markdown(
                f"Top-5 matches from {len(reference_rows)} references. Lower distance means "
                "more similar. " + threshold_note +
                "Only the selected segment's Top-1 determines its decision; "
                "there is no whole-recording decision."
            )
            result_outputs = []
            for rank in range(1, 6):
                with gr.Group(elem_classes=["result-card"]):
                    with gr.Row(elem_classes=["result-match-row"]):
                        description = gr.HTML()
                        reference_audio = gr.Audio(
                            label=f"Rank {rank} · Reference recording excerpt", interactive=False,
                        )
                result_outputs.extend([description, reference_audio])
        display_outputs = [segment_audio, decision_output] + result_outputs
        all_outputs = [segment_state, results_panel, segment_choice, search_status] + display_outputs
        search_button.click(
            clear_results,
            outputs=all_outputs,
            show_progress="hidden",
            js="""() => {
                document.querySelectorAll("audio, video").forEach(player => {
                    player.pause();
                    player.currentTime = 0;
                });
                return [[],
                    {__type__: "update", visible: false},
                    {__type__: "update", choices: [], value: null},
                    null,
                    {__type__: "update", value: null, playback_position: 0},
                    null,
                    ...Array.from({length: 5}, () => [
                        null, {__type__: "update", value: null, playback_position: 0}
                    ]).flat()
                ];
            }""",
            queue=False,
        ).then(
            retrieve,
            inputs=[query_file, skip_silence],
            outputs=all_outputs,
            show_progress="hidden",
            concurrency_limit=1,
        )
        segment_choice.input(
            select_segment,
            inputs=[segment_choice, segment_state],
            outputs=display_outputs,
            show_progress="minimal",
        )
        query_file.change(
            preview_query, inputs=query_file, outputs=[query_audio, query_video],
            show_progress="hidden",
        )
        query_file.change(clear_results, outputs=all_outputs, show_progress="hidden")
        skip_silence.change(clear_results, outputs=all_outputs, show_progress="hidden")
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-index", type=Path, default=CANON_INDEX)
    parser.add_argument("--audio-root", type=Path, default=CANON_AUDIO_ROOT)
    parser.add_argument("--reference-manifest", type=Path, default=CANON_MANIFEST)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 6, 8), default=4)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    rows = load_reference_index(args.feature_index, args.audio_root, args.reference_manifest)
    print(f"Loaded {len(rows)} reference recordings", flush=True)
    threshold_enabled = (
        (args.feature_index.resolve(), args.reference_manifest.resolve(), len(rows))
        in {
            (DEFAULT_INDEX.resolve(), DEFAULT_MANIFEST.resolve(), 304),
            (CANON_INDEX.resolve(), CANON_MANIFEST.resolve(), 305),
        }
    )
    demo = build_demo(rows, args.workers, threshold_enabled)
    demo.queue(max_size=4)
    # Gradio starts its localization before it injects custom head content.
    # Switch its built-in locale, then update the upload prompt, which Gradio
    # does not redraw when the locale changes after the component is mounted.
    english_locale = r"""<script type="module">
        const coreAsset = performance.getEntriesByType("resource")
            .map(entry => entry.name)
            .find(url => /\/assets\/core-[^/]+\.js$/.test(url));
        if (coreAsset) {
            const { changeLocale } = await import(coreAsset);
            changeLocale("en");
        }

        function translateUploadPrompt() {
            const upload = document.querySelector("button.upload-container");
            if (!upload) return;
            upload.setAttribute("aria-label", "Drop a query file here to upload");
            const prompt = upload.querySelector('[data-testid="upload-text"]');
            if (!prompt) return;
            for (const node of prompt.childNodes) {
                if (node.nodeType !== Node.TEXT_NODE) continue;
                if (node.textContent.includes("将音频拖放到此处")) {
                    node.textContent = node.textContent.replace("将音频拖放到此处", "Drop Audio Here");
                }
                if (node.textContent.includes("点击上传")) {
                    node.textContent = node.textContent.replace("点击上传", "Click to Upload");
                }
            }
            const orLabel = prompt.querySelector(".or");
            if (orLabel && orLabel.textContent.includes("或")) orLabel.textContent = "- or -";
        }
        new MutationObserver(translateUploadPrompt).observe(document.documentElement, {
            childList: true, subtree: true
        });
        translateUploadPrompt();
    </script>"""
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False,
                head=english_locale, css=RESULT_CARD_CSS, footer_links=[])


if __name__ == "__main__":
    main()
