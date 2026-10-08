"""Local Gradio demo for full-recording MusicNet retrieval."""

import argparse
import sys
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

ACCEPTANCE_THRESHOLD = 0.265
EVALUATED_QUERY_SECONDS = 30.0
QUERY_DURATION_TOLERANCE = 0.05
CANON_INDEX = DEFAULT_INDEX.with_name("musicnet_canon_demo_full_features_v1.csv")
CANON_MANIFEST = ROOT / "data/manifests/musicnet_canon_demo_full_v1.csv"
CANON_AUDIO_ROOT = ROOT / "data/raw"


def format_decision(matches, threshold_enabled):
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

    if top_match.score <= ACCEPTANCE_THRESHOLD:
        return (
            "### Possible match\n\n"
            f"Top-1: **{top_match.composer} — {top_match.composition} — {top_match.movement}** "
            f"(distance {top_match.score:.6f} ≤ {ACCEPTANCE_THRESHOLD:.3f}). "
            "This is a validation-based screening result, not proof of the same work."
        ), True
    return (
        "### No reliable match found\n\n"
        f"The Top-1 distance is {top_match.score:.6f}, above the "
        f"{ACCEPTANCE_THRESHOLD:.3f} threshold. "
        "The Top-5 list below is still available for listening and comparison."
    ), True


def format_match(rank, match, show_threshold_marker):
    marker = ""
    if show_threshold_marker and match.score <= ACCEPTANCE_THRESHOLD:
        marker = (
            f"  \nDistance ≤ {ACCEPTANCE_THRESHOLD:.3f}. "
            "Only the Top-1 result determines the decision above."
        )
    return (
        f"### Rank {rank}: {match.composer} — {match.composition} — {match.movement}\n"
        f"Reference ID: `{match.musicnet_id}`  \n"
        f"Matched interval in reference: **{match.start_seconds:.2f}–{match.end_seconds:.2f} s**  \n"
        f"ΔChroma-DTW distance: `{match.score:.6f}` (lower is more similar){marker}"
    )


def build_demo(reference_rows, workers, threshold_enabled):
    def retrieve(query_path):
        if not query_path:
            raise gr.Error("Please upload an audio file first.")
        try:
            matches = search_audio_top_k(query_path, reference_rows, workers=workers, top_k=5)
            reference_audios = [read_matched_audio(match) for match in matches]
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from error

        decision, show_threshold_marker = format_decision(matches, threshold_enabled)
        descriptions = [
            format_match(rank, match, show_threshold_marker)
            for rank, match in enumerate(matches, start=1)
        ]
        results = [item for pair in zip(descriptions, reference_audios) for item in pair]
        return [decision] + results + [None] * (10 - len(results))

    with gr.Blocks(title="Music Fingerprint Retrieval Demo") as demo:
        gr.Markdown("# Cross-Instrument Music Fingerprint Retrieval")
        gr.Markdown(
            "Upload at least 5 seconds of audio to find the five closest recordings and matching excerpts "
            "in the local reference library. This demo uses ΔChroma and subsequence DTW without transposition. "
            "Longer recordings may take more time, and query lengths other than 30 seconds have not been formally evaluated."
        )
        query_audio = gr.Audio(
            sources=["upload"], type="filepath", format="wav", label="Query audio (playable)"
        )
        search_button = gr.Button("Search", variant="primary")
        threshold_note = (
            f"For 30-second queries, the Top-1 distance is compared with the provisional "
            f"{ACCEPTANCE_THRESHOLD:.3f} threshold. "
            if threshold_enabled else
            "This library has no checked threshold, so only rankings are shown. "
        )
        gr.Markdown(
            f"Ranked by ΔChroma-DTW distance across {len(reference_rows)} reference recordings. "
            + threshold_note
            + "Other query lengths receive rankings only. "
            "A distance below the threshold does not prove that two recordings are the same work. "
            "The matched intervals are estimates; please listen to check them."
        )
        decision_output = gr.Markdown()
        result_outputs = []
        for rank in range(1, 6):
            with gr.Row():
                description = gr.Markdown()
                reference_audio = gr.Audio(label=f"Rank {rank} matched excerpt", interactive=False)
            result_outputs.extend([description, reference_audio])
        all_outputs = [decision_output] + result_outputs
        search_button.click(
            lambda: [None] * 11,
            outputs=all_outputs,
            js="""() => {
                document.querySelectorAll("audio").forEach(player => {
                    player.pause();
                    player.currentTime = 0;
                });
                return Array(11).fill(null);
            }""",
            queue=False,
        ).then(
            retrieve,
            inputs=query_audio,
            outputs=all_outputs,
            concurrency_limit=1,
        )
        query_audio.change(lambda: [None] * 11, outputs=all_outputs)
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
            upload.setAttribute("aria-label", "Drop an audio file here to upload");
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
                head=english_locale, footer_links=[])


if __name__ == "__main__":
    main()
