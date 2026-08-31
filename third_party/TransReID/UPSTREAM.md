# TransReID upstream provenance

This directory is a vendored source snapshot used by ReID_FBH. It is not a
second Git repository and does not depend on `external/TransReID` at runtime.

## Source

- Repository: <https://github.com/damo-cv/TransReID.git>
- Commit: `dec55046fcdfadee14e2c28e2df89305d8f7557a`
- Snapshot date: 2026-08-28
- Upstream license: MIT; the original `LICENSE` is retained in this directory.

The snapshot contains 89 of the 95 files tracked at the recorded commit. The
following files are intentionally excluded because they are not runtime source:

- upstream `.gitignore`;
- three files under `figs/`;
- `datasets/keypoint_train.txt`;
- `datasets/keypoint_test.txt`.

The two keypoint text files account for about 8.5 MiB and are unrelated to the
DeiT-Small global baseline used by this project.

## Local compatibility patch

Only one upstream source file differs at snapshot creation:

- `model/backbones/vit_pytorch.py`: replace the removed private import
  `torch._six.container_abcs` with the public standard-library
  `collections.abc.Iterable`. This preserves `_ntuple` behavior and is required
  by PyTorch 2.6.

No architecture, tensor shape, loss, or evaluation behavior is changed by this
patch. Future local changes must be added here with their reason and validation.

## Dependency policy

The upstream `requirements.txt` is preserved as provenance, not used as this
project's installation lock:

- `yacs` is required by the upstream configuration object and is pinned by the
  project runtime requirements;
- `timm` is imported only by the legacy upstream data-loader entry point for
  `RandomErasing`; ReID_FBH will use a project-owned MoRe loader, so `timm` is
  not a T006-A runtime dependency unless a later import test proves otherwise;
- `opencv-python` is listed upstream but no `cv2` import exists in the vendored
  Python source, so it is not installed without new runtime evidence.

Project commands must use the tracked adapter/check tools in the repository
root. The original `train.py`, `test.py`, dataset loaders, and configs remain in
the snapshot for traceability; they are not the frozen MoRe experiment entry
points.
