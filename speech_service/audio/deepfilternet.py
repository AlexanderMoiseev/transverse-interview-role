from __future__ import annotations

from pathlib import Path


def enhance_with_dfn3(input_path: str | Path, output_path: str | Path) -> None:
    """Optional DeepFilterNet3 preprocessing."""
    from df.enhance import enhance, init_df, load_audio, save_audio

    model, df_state, _ = init_df(default_model="DeepFilterNet3")
    audio, _ = load_audio(str(input_path), sr=df_state.sr())
    enhanced = enhance(model, df_state, audio)
    save_audio(str(output_path), enhanced, df_state.sr())
