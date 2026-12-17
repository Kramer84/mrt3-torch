"""Download the MRT3 files this port needs from Hugging Face (google/magenta-realtime-3, CC BY 4.0).

    python tools/download.py [--dest DIR] [--only-resources]

Layout is the one magenta-rt uses (DIR/checkpoints, DIR/resources), so the official JAX code
(used for the reference outputs) finds the same files. Interrupted downloads resume.
Not downloaded: the MLX exports (*.mlxfn, 2.9 GB), which only run on MLX, and
resources/spectrostream/*: the checkpoint already holds the SpectroStream codec (params/soundstream).
"""

import argparse
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO, REVISION = "google/magenta-realtime-3", "mrt3-3.0.0"
RESOURCES = [
    "resources/musiccoca/audio_preprocessor.tflite",   # MusicCoCa style model, run with LiteRT
    "resources/musiccoca/music_encoder.tflite",
    "resources/musiccoca/text_encoder.tflite",
    "resources/musiccoca/mapper.tflite",
    "resources/musiccoca/pretrained_vector_quantizer.tflite",
    "resources/musiccoca/spm.model",
]
CHECKPOINT = "checkpoints/mrt3_base.safetensors"  # 9.5 GB, float32: depthformer and SpectroStream codec


def default_dest() -> Path:
    return Path(os.environ.get("MRT3_HOME", Path.home() / "Documents/Magenta/magenta-rt-v3"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=default_dest())
    p.add_argument("--only-resources", action="store_true")
    a = p.parse_args()
    for f in RESOURCES + ([] if a.only_resources else [CHECKPOINT]):
        print(f, flush=True)
        hf_hub_download(REPO, f, revision=REVISION, local_dir=a.dest)


if __name__ == "__main__":
    main()
