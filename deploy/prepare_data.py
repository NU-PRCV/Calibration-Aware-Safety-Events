"""Make a small copy of WILDTRACK for the cloud demo.

The Streamlit demo only shows cameras C1 and C6, so this copies:
  - annotations_positions/  (all JSON files; small)
  - calibrations/           (intrinsic_zero + extrinsic XML; small)
  - Image_subsets/C1 and C6 (only annotated frames, saved as JPEG)

Run it once from the repo's top folder, before building the Docker image:
    python deploy/prepare_data.py
Optional:
    python deploy/prepare_data.py --src data/Wildtrack_dataset --dst deploy_data/Wildtrack_dataset --quality 85
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2

CAMERAS = ["C1", "C6"]
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="data/Wildtrack_dataset", help="full WILDTRACK folder")
    parser.add_argument("--dst", default="deploy_data/Wildtrack_dataset", help="where the small copy goes")
    parser.add_argument("--quality", type=int, default=85, help="JPEG quality (1-100)")
    args = parser.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    if not (src / "annotations_positions").is_dir():
        raise SystemExit(f"Can't find {src / 'annotations_positions'}. Run this from the repo's top folder.")

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    # Annotations and calibrations: copied as they are.
    shutil.copytree(src / "annotations_positions", dst / "annotations_positions")
    for sub in ("intrinsic_zero", "extrinsic"):
        shutil.copytree(src / "calibrations" / sub, dst / "calibrations" / sub)

    # Images: only frames that have an annotation, re-saved as JPEG.
    stems = sorted(p.stem for p in (src / "annotations_positions").glob("*.json"))
    total_bytes = 0
    for cam in CAMERAS:
        out_dir = dst / "Image_subsets" / cam
        out_dir.mkdir(parents=True)
        for stem in stems:
            image_path = next(
                (src / "Image_subsets" / cam / f"{stem}{s}" for s in IMAGE_SUFFIXES
                 if (src / "Image_subsets" / cam / f"{stem}{s}").is_file()),
                None,
            )
            if image_path is None:
                raise SystemExit(f"No image for frame {stem} in {src / 'Image_subsets' / cam}")
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise SystemExit(f"Could not read {image_path}")
            out_path = out_dir / f"{stem}.jpg"
            cv2.imwrite(str(out_path), image, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            total_bytes += out_path.stat().st_size
        print(f"{cam}: {len(stems)} frames")

    print(f"Done: {dst}  (images: {total_bytes / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
