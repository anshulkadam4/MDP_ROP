"""Streamlit interface for a local, non-clinical ROP research demonstration."""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from src.research_demo import (
    ImageAnalysis,
    UploadValidationError,
    analyze_image,
    build_dummy_mil_model,
    decode_uploaded_image,
    patch_grid_visualization,
    retinal_mask_visualization,
    run_dummy_mil_forward,
)


@st.cache_resource(show_spinner=False)
def _get_demo_model():
    """Reuse one randomly initialized model; no pretrained weights are loaded."""
    return build_dummy_mil_model()


@st.cache_data(show_spinner=False)
def _cached_image_analysis(filename: str, content: bytes) -> tuple[ImageAnalysis, float]:
    """Cache image-local preprocessing and quality work across UI reruns."""
    started = time.perf_counter()
    image = decode_uploaded_image(filename, content)
    analysis = analyze_image(image)
    return analysis, time.perf_counter() - started


def _render_engineering_summary(analysis: ImageAnalysis, elapsed_seconds: float) -> None:
    height, width = analysis.original_image.shape[:2]
    eligible_count = sum(patch.eligible for patch in analysis.preprocessing.patches)
    columns = st.columns(4)
    columns[0].metric("Original dimensions", f"{width} × {height}")
    columns[1].metric("Generated patches", str(len(analysis.preprocessing.patches)))
    columns[2].metric("Eligible patches", f"{eligible_count} / 16")
    columns[3].metric("Processing time", f"{elapsed_seconds:.3f} s")


def _render_patch_explorer(analysis: ImageAnalysis) -> None:
    st.subheader("Patch explorer")
    st.caption("Original-image coordinates are shown as (x₀, y₀, x₁, y₁), in pixels.")
    patches = analysis.preprocessing.patches
    for start in range(0, len(patches), 4):
        columns = st.columns(4)
        for column, patch in zip(columns, patches[start : start + 4]):
            with column:
                status = "Eligible" if patch.eligible else "Ineligible"
                status_color = "green" if patch.eligible else "red"
                st.image(patch.image, use_container_width=True)
                st.markdown(f"**Patch {patch.index}** · :{status_color}[{status}]")
                st.caption(
                    f"Grid {patch.grid_index} · coords {tuple(round(value, 1) for value in patch.original_image_coordinates)}\n\n"
                    f"Retinal coverage: {patch.retinal_coverage_percent:.1f}%"
                )


def _render_quality(analysis: ImageAnalysis) -> None:
    st.subheader("Preliminary patch-quality measurements")
    st.info(
        "Sharpness, glare, and combined quality are preliminary engineering metrics. "
        "They are not clinical quality grades and have not been clinically validated. "
        "Retinal coverage is reused directly from preprocessing."
    )
    quality_by_index = {quality.patch_index: quality for quality in analysis.patch_quality}
    rows = []
    for patch in analysis.preprocessing.patches:
        quality = quality_by_index[patch.index]
        rows.append(
            {
                "Patch": patch.index,
                "Eligibility": "Eligible" if patch.eligible else "Ineligible",
                "Sharpness (Laplacian variance)": round(quality.sharpness, 3),
                "Glare (%)": round(quality.glare_percent, 2),
                "Coverage (%)": round(quality.retinal_coverage * 100, 2),
                "Combined score": round(quality.combined_score, 5),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def _render_mil_demo() -> None:
    st.header("MIL architecture demonstration")
    st.warning(
        "This is a separate forward-pass demonstration with random dummy tensors and an untrained, "
        "randomly initialized MobileNetV2 model. It does not process the uploaded image and does "
        "not produce ROP predictions. No pretrained weights are downloaded or loaded."
    )
    st.code(
        "patches → MobileNetV2 embeddings → gated attention + β log(q) → pooled vector → task logits",
        language="text",
    )
    if not st.button("Run dummy forward pass", type="primary"):
        st.caption("Run the demonstration to display illustrative attention weights.")
        return

    try:
        with st.spinner("Running a local MobileNetV2 dummy forward pass on CPU…"):
            output = run_dummy_mil_forward(_get_demo_model())
    except Exception as exc:  # Keep runtime/dependency problems visible in the interface.
        st.error(f"The architecture demonstration could not run: {exc}")
        return

    weights = output.attention_weights[0].detach().cpu().tolist()
    validity = output.valid_patch_mask[0].detach().cpu().tolist()
    st.caption("Illustrative attention weights from one dummy bag; they are not an explanation of an image.")
    chart = pd.DataFrame(
        {"Attention weight": weights},
        index=[f"Patch {index}" for index in range(len(weights))],
    )
    st.bar_chart(chart)
    st.table(
        pd.DataFrame(
            {
                "Dummy patch": [f"Patch {index}" for index in range(len(weights))],
                "Eligible in demo": validity,
                "Attention weight": [round(weight, 5) for weight in weights],
            }
        )
    )
    with st.expander("Raw untrained task-head logits (not ROP assessments)"):
        for task, logits in output.task_logits.items():
            st.write(f"**{task}**: {logits[0].detach().cpu().tolist()}")


def main() -> None:
    st.set_page_config(page_title="ROP Attention MIL Research Demo", layout="wide")
    st.title("Attention-Based Multiple Instance Learning for ROP Screening")
    st.caption(
        "Local research prototype · preprocessing and model outputs are demonstrations, "
        "not clinical assessments."
    )
    st.markdown(
        "Upload a fundus image to inspect the preliminary retinal mask, fixed patch grid, "
        "and engineering quality metrics. Uploaded image data are processed locally by this app."
    )

    uploaded_file = st.file_uploader(
        "Upload a retinal image",
        type=("jpg", "jpeg", "png"),
        accept_multiple_files=False,
        help="Supported formats: JPG, JPEG, PNG.",
    )
    if uploaded_file is not None:
        try:
            with st.spinner("Validating and analyzing the image locally…"):
                analysis, elapsed_seconds = _cached_image_analysis(
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                )
        except UploadValidationError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Image processing failed: {exc}")
        else:
            _render_engineering_summary(analysis, elapsed_seconds)
            if analysis.retinal_field.used_fallback:
                st.warning(
                    "The retinal-field heuristic used its fallback mask: "
                    f"{analysis.retinal_field.reason or 'automatic estimate was unreliable'}. "
                    "Please treat this visualization as preliminary."
                )

            st.header("Uploaded image")
            st.image(analysis.original_image, caption=uploaded_file.name, use_container_width=True)

            st.header("Preprocessing")
            st.caption(
                "The image is fitted into a 768 × 768 canvas with aspect ratio preserved. "
                "The retinal mask uses a preliminary heuristic, not a validated segmentation model."
            )
            canvas_columns = st.columns(3)
            canvas_columns[0].image(
                analysis.preprocessing.processed_image,
                caption="768 × 768 fitted image",
                use_container_width=True,
            )
            canvas_columns[1].image(
                retinal_mask_visualization(analysis.preprocessing.retinal_field_mask),
                caption="Estimated retinal field mask (white = included)",
                use_container_width=True,
            )
            canvas_columns[2].image(
                patch_grid_visualization(analysis.preprocessing),
                caption="Patch grid (green = eligible, red = ineligible)",
                use_container_width=True,
            )

            _render_patch_explorer(analysis)
            _render_quality(analysis)

    st.divider()
    _render_mil_demo()
    st.divider()
    st.caption(
        "Research prototype only. No training, diagnostic inference, clinical validation, "
        "or external image transfer is performed by this demonstration."
    )


if __name__ == "__main__":
    main()
