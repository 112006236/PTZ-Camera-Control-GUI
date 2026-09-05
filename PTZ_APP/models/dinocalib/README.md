# DINOCalib checkpoint

Place the trained court-detection checkpoint in this directory as:

```text
best.pth
```

The PTZ tracking checkpoint remains at `models/model.pth`; these models serve
different purposes and must not replace one another.

The worker also accepts `model.pth` as a compatibility fallback. You can
override the court checkpoint at runtime with `DINOCALIB_WEIGHTS`.

The checkpoint uses the `vits16plus` backbone, matching the original
`run_single_image.py`. Override it only when using a different compatible
checkpoint:

```text
DINOCALIB_BACKBONE=vits16plus
```
Large `.pth` files in this directory are ignored by Git. Use Git LFS or an
external release/download location if the checkpoint must be shared.
