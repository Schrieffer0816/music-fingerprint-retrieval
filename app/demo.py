"""Local Gradio demo for full-recording MusicNet retrieval."""

import argparse
from html import escape
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402

from src.full_recording_search import (  # noqa: E402
    DEFAULT_INDEX,
    DEFAULT_MANIFEST,
    load_reference_index,
    read_matched_audio,
    search_audio_top_k,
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
RESULT_CARD_CSS = """
.result-card {
    margin-bottom: 12px;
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
            "### Threshold not applied\n\n"
            "This reference library has not been checked against the 0.265 threshold. "
            "The Top-5 list below is for listening and comparison only."
        ), False

    top_match = matches[0]
    if abs(top_match.query_seconds - EVALUATED_QUERY_SECONDS) > QUERY_DURATION_TOLERANCE:
        return (
            "### Threshold not applied\n\n"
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
            "### Possible match\n\n"
            f"Top-1: **{top_match.composer} — {top_match.composition} — {top_match.movement}** "
            f"(distance {top_match.score:.6f} ≤ {ACCEPTANCE_THRESHOLD:.3f}). "
            "This is a screening result, not proof of the same work."
            + format_note
        ), True
    return (
        "### No reliable match found\n\n"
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
        f"Matched interval: <strong>{match.start_seconds:.2f}–{match.end_seconds:.2f} s</strong></p>"
        f"<p class='match-score {score_class}'>Distance: {match.score:.6f} {status}</p>"
    )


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

    def retrieve(query_file_path):
        if not query_file_path:
            raise gr.Error("Please upload one audio file or MP4 video.")

        try:
            with tempfile.TemporaryDirectory(prefix="music-fingerprint-query-") as temp_dir:
                query_path, query_format_checked = prepare_query_audio(query_file_path, temp_dir)
                matches = search_audio_top_k(
                    query_path, reference_rows, workers=workers, top_k=5
                )
                reference_audios = [read_matched_audio(match) for match in matches]
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from error

        decision, show_threshold_marker = format_decision(
            matches,
            threshold_enabled,
            query_format_checked=query_format_checked,
        )
        descriptions = [
            format_match(rank, match, show_threshold_marker)
            for rank, match in enumerate(matches, start=1)
        ]
        results = [
            item
            for description, reference_audio in zip(descriptions, reference_audios)
            for item in (description, gr.update(value=reference_audio, playback_position=0))
        ]
        return [decision] + results + [None] * (10 - len(results))

    def clear_results():
        return [None] + [
            item
            for _ in range(5)
            for item in (None, gr.update(value=None, playback_position=0))
        ]

    with gr.Blocks(title="Music Fingerprint Retrieval Demo") as demo:
        gr.Markdown("# Cross-Instrument Music Fingerprint Retrieval")
        gr.Markdown(
            "Upload one audio or video file (at least 5 seconds) to find the five closest "
            "reference recordings and their matching excerpts. For video, retrieval uses "
            "only the audio track. Longer recordings may take more time."
        )
        query_file = gr.File(
            file_count="single",
            file_types=sorted(SUPPORTED_SUFFIXES),
            type="filepath",
            label="Query file — WAV, MP3, FLAC, OGG, M4A, or MP4",
        )
        query_audio = gr.Audio(label="Query audio preview", interactive=False, visible=False)
        query_video = gr.Video(
            format=None,
            include_audio=True,
            label="Query video preview",
            interactive=False,
            visible=False,
        )
        search_button = gr.Button("Search", variant="primary")
        threshold_note = (
            f"For 30-second queries, the Top-1 result is compared with the provisional "
            f"{ACCEPTANCE_THRESHOLD:.3f} threshold, validated only with WAV queries. "
            if threshold_enabled else
            "This library has no checked threshold, so only rankings are shown. "
        )
        gr.Markdown(
            f"Searching {len(reference_rows)} references with ΔChroma and subsequence DTW. "
            + threshold_note
            + "Lower distance means more similar. Only Top-1 determines the threshold decision. "
            "Other lengths show rankings only. A threshold decision is not proof of the same work; "
            "listen to check the estimated intervals."
        )
        if not ffmpeg_available:
            gr.Markdown(
                "WAV queries are available now. To enable MP3, FLAC, OGG, M4A, and MP4, "
                "install the project dependencies with `python -m pip install -r requirements.txt`. "
                "If FFmpeg is still unavailable, install it on your computer and restart the demo."
            )
        decision_output = gr.Markdown()
        result_outputs = []
        for rank in range(1, 6):
            with gr.Group(elem_classes=["result-card"]):
                with gr.Row():
                    description = gr.HTML()
                    reference_audio = gr.Audio(label=f"Rank {rank} matched excerpt", interactive=False)
            result_outputs.extend([description, reference_audio])
        all_outputs = [decision_output] + result_outputs
        search_button.click(
            clear_results,
            outputs=all_outputs,
            show_progress="hidden",
            js="""() => {
                document.querySelectorAll("audio, video").forEach(player => {
                    player.pause();
                    player.currentTime = 0;
                });
                return [null, ...Array.from({length: 5}, () => [
                    null, {__type__: "update", value: null, playback_position: 0}
                ]).flat()];
            }""",
            queue=False,
        ).then(
            retrieve,
            inputs=query_file,
            outputs=all_outputs,
            show_progress="minimal",
            concurrency_limit=1,
        )
        query_file.change(
            preview_query, inputs=query_file, outputs=[query_audio, query_video],
            show_progress="hidden",
        )
        query_file.change(clear_results, outputs=all_outputs, show_progress="hidden")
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
