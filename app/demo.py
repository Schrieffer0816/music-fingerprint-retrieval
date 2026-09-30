"""Local Gradio demo for full-recording MusicNet retrieval."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402

from src.full_recording_search import (  # noqa: E402
    DEFAULT_AUDIO_ROOT,
    DEFAULT_INDEX,
    DEFAULT_MANIFEST,
    load_reference_index,
    read_matched_audio,
    search_audio_top_k,
)


def build_demo(reference_rows, workers):
    def retrieve(query_path):
        if not query_path:
            raise gr.Error("Please upload an audio file first.")
        try:
            matches = search_audio_top_k(query_path, reference_rows, workers=workers, top_k=5)
            reference_audios = [read_matched_audio(match) for match in matches]
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from error

        descriptions = []
        for rank, match in enumerate(matches, start=1):
            descriptions.append(
                f"### Rank {rank}: {match.composer} — {match.composition} — {match.movement}\n"
                f"MusicNet ID: `{match.musicnet_id}`  \n"
                f"Matched interval in reference: **{match.start_seconds:.2f}–{match.end_seconds:.2f} s**  \n"
                f"ΔChroma-DTW distance: `{match.score:.4f}` (lower is more similar)"
            )
        results = [item for pair in zip(descriptions, reference_audios) for item in pair]
        return results + [None] * (10 - len(results))

    with gr.Blocks(title="Music Fingerprint Retrieval Demo") as demo:
        gr.Markdown("# Cross-Instrument Music Fingerprint Retrieval")
        gr.Markdown(
            "Upload at least 5 seconds of audio to find the five closest recordings and matching excerpts "
            "in the local MusicNet library. This demo uses ΔChroma and subsequence DTW without transposition. "
            "Longer recordings may take more time, and query lengths other than 30 seconds have not been formally evaluated."
        )
        query_audio = gr.Audio(
            sources=["upload"], type="filepath", format="wav", label="Query audio (playable)"
        )
        search_button = gr.Button("Search", variant="primary")
        gr.Markdown(
            f"Ranked by ΔChroma-DTW distance across {len(reference_rows)} reference recordings. "
            "A high rank does not prove that two recordings are the same work. "
            "The matched intervals are estimates; please listen to check them."
        )
        result_outputs = []
        for rank in range(1, 6):
            with gr.Row():
                description = gr.Markdown()
                reference_audio = gr.Audio(label=f"Rank {rank} matched excerpt", interactive=False)
            result_outputs.extend([description, reference_audio])
        search_button.click(
            lambda: [None] * 10,
            outputs=result_outputs,
            js="""() => {
                document.querySelectorAll("audio").forEach(player => {
                    player.pause();
                    player.currentTime = 0;
                });
                return Array(10).fill(null);
            }""",
            queue=False,
        ).then(
            retrieve,
            inputs=query_audio,
            outputs=result_outputs,
            concurrency_limit=1,
        )
        query_audio.change(lambda: [None] * 10, outputs=result_outputs)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--audio-root", type=Path, default=DEFAULT_AUDIO_ROOT)
    parser.add_argument("--reference-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 6, 8), default=4)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    rows = load_reference_index(args.feature_index, args.audio_root, args.reference_manifest)
    print(f"Loaded {len(rows)} MusicNet references", flush=True)
    demo = build_demo(rows, args.workers)
    demo.queue(max_size=4)
    # Gradio localizes built-in upload and player text from the browser locale.
    # Set it before the frontend module starts so the demo stays in English.
    english_locale = """<script>
        Object.defineProperty(navigator, "language", {
            configurable: true, get: () => "en-US"
        });
        Object.defineProperty(navigator, "languages", {
            configurable: true, get: () => ["en-US", "en"]
        });
    </script>"""
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False, head=english_locale)


if __name__ == "__main__":
    main()
