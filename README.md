# A1 – Video background separation with low-rank + sparse models

Put these files in the SAME folder of your Jupyter workspace:

    A1_video_rpca.ipynb   <- the notebook (already executed; outputs included)
    rpca.py               <- all algorithms, synthetic generator, metrics, video loader
    requirements.txt      <- pip install -r requirements.txt

The notebook creates `figures/` and `data/` itself, and downloads the sample clip
(`vtest.avi`, OpenCV sample data) into `data/` on first run.

Use your own clip: set `CLIP` in section 3 to a video file (phone video works) or to a
ChangeDetection.net folder of frames, e.g. "data/pedestrians/input".

Run time: about 7 minutes end to end on 2 CPU cores. The slowest cells are the
tau/lambda sweep (section 5) and the noise-level table (section 4). To speed up,
shrink `a_grid`/`b_grid` or the seeds loop.
