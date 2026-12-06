# Standalone demo assets

Two C1 frames and the C1 calibration files needed to run `demo.py` without downloading the full WILDTRACK dataset.

| Path | Contents |
|---|---|
| `frames/00000025.jpg`, `frames/00000935.jpg` | Busy annotated C1 frames (1920×1080 JPG, quality 85; original pixel size kept so *H\** still applies) |
| `calibrations/intrinsic_zero/intr_CVLab1.xml` | Undistorted intrinsics for C1 (CVLab1) |
| `calibrations/extrinsic/extr_CVLab1.xml` | Extrinsics for C1 (`rvec`, `tvec` in cm) |

These files come from [WILDTRACK](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/) (Chavdarova et al., CVPR 2018). Cite that paper if you reuse them. The layout under `calibrations/` matches what `src/geometry.load_camera_calibration` expects, so `demo/` can be passed as the data root.
