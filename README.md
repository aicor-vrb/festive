# Feuerzangenbowle demo on Binder

The PR2 ladles Feuerzangenbowle into a cup and hands the cup to the camera, as a
recording in the [cramera](https://github.com/AICOR-Solutions/cramera) viewer.

## Open it

```
https://binder.intel4coro.de/v2/gh/aicor-vrb/festive/main?urlpath=cramera/%3Fscene%3Dfestive_punch%26fullscreen
```

The first launch builds the image and takes a few minutes; later ones start in about a
minute. `urlpath=lab` opens JupyterLab instead.

## What is here

- `demo/` the demonstration: `punch_demo.py`, `festive_table.py`, `card_look.py` and the
  card scene in `resources/`; see `demo/README.md` for how to run it.
- `scenes/festive_punch/` the recording of that run, which Binder shows. Its trajectory
  is gzipped here and unpacked in the image.
- `binder/` the image: the cramera viewer on IntEL4CoRo's Jupyter ROS 2 image, served by
  Jupyter's server proxy at `/cramera/`.
