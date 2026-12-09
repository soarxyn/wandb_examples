import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Weights & Biases feature tour")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 🪄 Weights & Biases: a hands-on feature tour

    Every section below creates one or more **W&B runs** in a single example project.
    The sections build on each other: run them top to bottom and you end up with a project
    that has every panel type, plus artifacts with lineage, a sweep and a report.

    | # | Section | What you will see in the W&B UI |
    |---|---------|----------------------------------|
    | 1 | Run basics | config, tags, notes, custom x-axes, summaries, console logs, saved files, code, alerts, system metrics |
    | 2 | Rich media | images (with masks & boxes), video, audio, HTML, histograms, 3D point clouds, molecules, Plotly |
    | 3 | Tables | dataframes, media in cells, computed columns, mutable / incremental tables, joined tables |
    | 4 | Charts & curves | line, scatter, bar, histogram, multi-line, confusion matrix, PR & ROC curves, **custom Vega charts** |
    | 5 | Artifacts | dataset versioning, aliases, metadata, references, TTL, lineage, downloads |
    | 6 | PyTorch training | loss curves, `run.watch` gradients/weights, model graph, profiler traces, checkpoints, prediction tables, model registry |
    | 7 | 🤗 Transformers | auto-instrumentation via `report_to="wandb"`, model upload, text prediction tables |
    | 8 | Sweeps | Bayesian search, hyperband early stopping, parallel coordinates, parameter importance |
    | 9 | TensorBoard | `sync_tensorboard=True` |
    | 10 | Run lifecycle | resume, rewind, fork, grouped runs, offline mode + `wandb sync` |
    | 11 | Public API | query runs, read history & system metrics back as dataframes, edit runs after the fact |
    | 12 | Reports API | build a shareable report from code |

    Heavy sections only start when you press their **▶ Run** button. When the notebook runs as a
    script (`uv run wandb_tour.py`) every section runs automatically.
    """)
    return


@app.cell
def _():
    import io
    import math
    import os
    import subprocess
    import sys
    import tempfile
    from datetime import timedelta
    from functools import partial
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import wandb

    return (
        F,
        Path,
        go,
        io,
        math,
        mo,
        nn,
        np,
        os,
        partial,
        pd,
        plt,
        subprocess,
        sys,
        tempfile,
        timedelta,
        torch,
        wandb,
    )


@app.cell(hide_code=True)
def _(mo):
    _args = mo.cli_args()
    project_in = mo.ui.text(value=_args.get("project", "wandb-feature-tour"), label="Project")
    entity_in = mo.ui.text(value=_args.get("entity", ""), label="Entity (blank = your default)")
    mode_in = mo.ui.dropdown(
        ["online", "offline", "disabled"], value=_args.get("mode", "online"), label="Mode"
    )
    AUTORUN = mo.app_meta().mode == "script"
    mo.vstack(
        [
            mo.md("## ⚙️ Settings\n`online` streams to wandb.ai, `offline` writes to `./wandb` for a later `wandb sync`, `disabled` makes every call a no-op (handy in CI)."),
            mo.hstack([project_in, entity_in, mode_in], justify="start"),
        ]
    )
    return AUTORUN, entity_in, mode_in, project_in


@app.cell
def _(AUTORUN, Path, entity_in, mo, mode_in, partial, project_in, wandb):
    PROJECT = project_in.value
    ENTITY = entity_in.value or None
    MODE = mode_in.value
    WORKDIR = Path("outputs")
    WORKDIR.mkdir(exist_ok=True)

    if MODE == "online":
        # Uses WANDB_API_KEY or ~/.netrc; prompts for a key if neither is set.
        wandb.login()

    # Every run in the tour goes to the same project; keyword args override these defaults.
    init = partial(wandb.init, project=PROJECT, entity=ENTITY, mode=MODE)

    def link(run):
        """Markdown link to a finished run (offline/disabled runs have no URL)."""
        if MODE != "online":
            return mo.md(f"✅ `{run.name}` finished ({MODE} mode, nothing uploaded)")
        return mo.md(f"✅ **{run.name}** → [{run.url}]({run.url})")

    def gate(button, needs_online=False):
        mo.stop(needs_online and MODE != "online", mo.md("⚠️ This section needs **online** mode.").callout(kind="warn"))
        mo.stop(not (button.value or AUTORUN), mo.md("*Press ▶ above to run this section.*").callout())

    mo.md(f"Logging to **{ENTITY or 'default entity'}/{PROJECT}** in `{MODE}` mode.")
    return ENTITY, MODE, PROJECT, WORKDIR, gate, init, link


@app.cell(hide_code=True)
def _(mo):
    btn_basics = mo.ui.run_button(label="▶ Run section 1")
    mo.vstack(
        [
            mo.md(r"""
    ## 1 · Run basics

    * `wandb.init(...)`: `config`, `tags`, `notes`, `group`, `job_type` and `settings`. Used as a context manager, the run is finished for you.
    * `run.config` is a dict-like store of hyperparameters (nested dicts are fine) and can be filtered or grouped in the runs table.
    * `run.log(...)`: each call is one **step**. `commit=False` merges several calls into one step.
    * `run.define_metric(...)`: a custom x-axis (`epoch`), glob patterns, the summary aggregation (`min` / `max` / `mean` / `last`) and hidden metrics.
    * `run.summary`: the single value per run shown in the runs table.
    * `print()` output appears in the run's **Logs** tab; `run.save` and `run.log_code` upload files and code.
    * `run.alert(...)`: sends an email or Slack notification (set this up in your W&B user settings).
    * **System metrics** (CPU, RAM, disk, network, GPU / Apple silicon) are collected automatically; `x_stats_sampling_interval` sets how often.
    """),
            btn_basics,
        ]
    )
    return (btn_basics,)


@app.cell
def _(Path, btn_basics, gate, init, link, math, np, wandb):
    gate(btn_basics)

    with init(
        name="01-basics",
        group="basics",
        job_type="tour",
        tags=["tour", "basics"],
        notes="Config, logging, define_metric, summaries, files, alerts.",
        config={"lr": 1e-3, "batch_size": 64, "optimizer": {"name": "adam", "betas": [0.9, 0.999]}},
        settings=wandb.Settings(x_stats_sampling_interval=1.0),
    ) as _run:
        _run.config.update({"architecture": "toy"})
        _run.config.dropout = 0.1  # attribute-style works too

        _run.define_metric("epoch")
        _run.define_metric("val/*", step_metric="epoch")  # val charts use epoch as their x-axis
        _run.define_metric("train/loss", summary="min")
        _run.define_metric("val/acc", summary="max")
        _run.define_metric("debug/*", hidden=True)  # logged, but no auto-generated panel

        _rng = np.random.default_rng(0)
        for _step in range(300):
            _lr = 1e-3 * 0.5 * (1 + math.cos(math.pi * _step / 300))
            _run.log({"train/loss": math.exp(-_step / 60) + 0.05 * _rng.random(), "train/lr": _lr}, commit=False)
            _run.log({"debug/noise": _rng.normal()})  # commits the step started above
            if _step % 30 == 29:
                _epoch = _step // 30
                _run.log({"epoch": _epoch, "val/acc": 1 - math.exp(-(_epoch + 1) / 3), "val/loss": math.exp(-_epoch / 4)})
                print(f"epoch {_epoch} done")  # appears in the Logs tab

        _run.summary["best_epoch"] = 9
        _run.summary.update({"notes": "summary values can be any JSON-serialisable value"})
        _run.tags = _run.tags + ("finished",)

        _f = Path(_run.dir) / "artifacts_note.txt"
        _f.write_text("Files saved with run.save show up in the run's Files tab.\n")
        _run.save(str(_f), base_path=_run.dir, policy="now")
        _run.log_code(".", include_fn=lambda p: p.endswith("wandb_tour.py"))  # this notebook is plain .py
        _run.alert(title="Basics finished", text="Section 1 of the W&B tour is done.", level=wandb.AlertLevel.INFO)

        basics_out = link(_run)
    basics_out
    return


@app.cell(hide_code=True)
def _(mo):
    btn_media = mo.ui.run_button(label="▶ Run section 2")
    mo.vstack(
        [
            mo.md(r"""
    ## 2 · Rich media

    Any `wandb.*` data type can be passed to `run.log`. If you log it at several steps, the media panel gets a **step slider**.

    * `wandb.Image`: numpy arrays, PIL images or matplotlib figures, with **segmentation masks**, **bounding boxes** and class labels you can toggle in the UI
    * `wandb.Video`: `(T, C, H, W)` arrays → mp4 / gif
    * `wandb.Audio`: waveforms
    * `wandb.Html`: arbitrary HTML, including rich text
    * `wandb.Histogram`: histograms that become a time-series heatmap
    * `wandb.Object3D`: point clouds with 3D boxes
    * `wandb.Molecule`: PDB / SDF / ... files
    * `wandb.Plotly`: fully interactive Plotly figures
    """),
            btn_media,
        ]
    )
    return (btn_media,)


@app.cell
def _(np):
    CLASS_LABELS = {0: "background", 1: "square", 2: "circle"}

    def make_scene(seed, size=128):
        """Synthetic image + segmentation mask + boxes, for segmentation/detection demos."""
        rng = np.random.default_rng(seed)
        img = np.full((size, size, 3), 30, np.uint8)
        mask = np.zeros((size, size), np.uint8)
        boxes = []
        yy, xx = np.mgrid[:size, :size]
        for cls in (1, 2):
            r = rng.integers(12, 24)
            cx, cy = rng.integers(r, size - r, 2)
            shape = (abs(xx - cx) < r) & (abs(yy - cy) < r) if cls == 1 else (xx - cx) ** 2 + (yy - cy) ** 2 < r**2
            img[shape] = rng.integers(80, 255, 3)
            mask[shape] = cls
            boxes.append(
                {
                    "position": {"minX": int(cx - r), "maxX": int(cx + r), "minY": int(cy - r), "maxY": int(cy + r)},
                    "domain": "pixel",
                    "class_id": cls,
                    "box_caption": CLASS_LABELS[cls],
                    "scores": {"confidence": float(rng.uniform(0.6, 1.0))},
                }
            )
        return img, mask, boxes

    return CLASS_LABELS, make_scene


@app.cell
def _(
    CLASS_LABELS,
    WORKDIR,
    btn_media,
    gate,
    go,
    init,
    link,
    make_scene,
    np,
    plt,
    wandb,
):
    gate(btn_media)

    with init(name="02-media", group="media", job_type="tour", tags=["tour", "media"]) as _run:
        _rng = np.random.default_rng(0)

        # Images with masks and boxes, logged at several steps (step slider in the UI)
        for _step in range(5):
            _imgs = []
            for _i in range(4):
                _img, _mask, _boxes = make_scene(seed=_step * 10 + _i)
                _imgs.append(
                    wandb.Image(
                        _img,
                        caption=f"scene {_i} @ step {_step}",
                        masks={"ground_truth": {"mask_data": _mask, "class_labels": CLASS_LABELS}},
                        boxes={"predictions": {"box_data": _boxes, "class_labels": CLASS_LABELS}},
                    )
                )
            _run.log({"media/scenes": _imgs, "media/weights": wandb.Histogram(_rng.normal(_step * 0.5, 1, 2000))})

        # Matplotlib figure, logged as a static image
        _fig, _ax = plt.subplots(figsize=(5, 3))
        _x = np.linspace(0, 10, 200)
        _ax.plot(_x, np.sin(_x), label="sin")
        _ax.plot(_x, np.cos(_x), label="cos")
        _ax.legend()
        _run.log({"media/matplotlib": wandb.Image(_fig)})
        plt.close(_fig)

        # Video: a bouncing ball, (T, C, H, W) uint8
        _frames = np.zeros((40, 3, 64, 64), np.uint8)
        _yy, _xx = np.mgrid[:64, :64]
        for _t in range(40):
            _cx, _cy = 8 + abs((_t * 3) % 96 - 48), 32 + 20 * np.sin(_t / 4)
            _frames[_t, :, ((_xx - _cx) ** 2 + (_yy - _cy) ** 2) < 36] = [255, 120, 0]
        _run.log({"media/video_mp4": wandb.Video(_frames, fps=12, format="mp4"), "media/video_gif": wandb.Video(_frames, fps=12, format="gif")})

        # Audio: an A-major chord
        _sr = 22050
        _tt = np.linspace(0, 2, 2 * _sr, endpoint=False)
        _chord = sum(np.sin(2 * np.pi * f * _tt) for f in (440, 554.37, 659.25)) / 3
        _run.log({"media/audio": wandb.Audio(_chord, sample_rate=_sr, caption="A major chord")})

        # HTML / rich text
        _run.log({"media/html": wandb.Html("<h2>Hello from W&B</h2><p>Arbitrary <b>HTML</b>, <i>styled text</i> and <span style='color:tomato'>colours</span>.</p>")})

        # 3D point cloud: a spiral coloured by height, plus a bounding box
        _n = 3000
        _th = np.linspace(0, 12 * np.pi, _n)
        _pts = np.c_[np.cos(_th) * _th, np.sin(_th) * _th, _th * 0.5]
        _rgb = np.c_[(255 * _pts[:, 2:3] / _pts[:, 2].max()).repeat(3, 1) * [1, 0.5, 0.2]]
        _box = wandb.box3d(center=[0, 0, 9], size=[80, 80, 18], orientation=[1, 0, 0, 0], color=[0, 255, 0], label="spiral", score=0.95)
        _run.log(
            {
                "media/point_cloud": wandb.Object3D(np.c_[_pts, _rgb]),
                "media/point_cloud_boxes": wandb.Object3D.from_point_cloud(points=np.c_[_pts, _rgb], boxes=[_box]),
            }
        )

        # Molecule: benzene written as a minimal PDB file
        _lines = []
        for _k, (_el, _r) in enumerate([("C", 1.39)] * 6 + [("H", 2.48)] * 6):
            _a = np.pi / 3 * (_k % 6)
            _lines.append(f"HETATM{_k + 1:5d} {_el + str(_k + 1):<4} BNZ A   1    {_r * np.cos(_a):8.3f}{_r * np.sin(_a):8.3f}{0:8.3f}  1.00  0.00          {_el:>2}")
        _pdb = WORKDIR / "benzene.pdb"
        _pdb.write_text("\n".join(_lines) + "\nEND\n")
        _run.log({"media/molecule": wandb.Molecule(str(_pdb), caption="benzene")})

        # Interactive Plotly figure
        _gx, _gy = np.meshgrid(np.linspace(-3, 3, 60), np.linspace(-3, 3, 60))
        _surf = go.Figure(go.Surface(z=np.sin(_gx * _gy) * np.exp(-(_gx**2 + _gy**2) / 6), colorscale="Viridis"))
        _surf.update_layout(title="Interactive surface")
        _run.log({"media/plotly_surface": wandb.Plotly(_surf)})

        media_out = link(_run)
    media_out
    return


@app.cell(hide_code=True)
def _(mo):
    btn_tables = mo.ui.run_button(label="▶ Run section 3")
    mo.vstack(
        [
            mo.md(r"""
    ## 3 · Tables

    `wandb.Table` is an interactive dataframe in the UI: you can sort, filter, group and query it, and cells can hold **images, audio, HTML and text**.

    * Build it from rows, columns or a pandas dataframe; add columns with `add_column`, and add derived columns with `add_computed_columns`
    * `log_mode="IMMUTABLE"` (the default) logs it once, `"MUTABLE"` lets you log it again after changing it, and `"INCREMENTAL"` appends rows during training (useful for LLM generations)
    * Tables can be stored in artifacts, and `wandb.JoinedTable` joins two of them on a key
    """),
            btn_tables,
        ]
    )
    return (btn_tables,)


@app.cell
def _(btn_tables, gate, init, link, make_scene, mo, np, pd, wandb):
    gate(btn_tables)

    with init(name="03-tables", group="tables", job_type="tour", tags=["tour", "tables"]) as _run:
        # Text table, built from a dataframe
        _df = pd.DataFrame(
            {
                "id": range(6),
                "prompt": ["Translate 'cat' to German", "2+2=?", "Capital of France?", "Opposite of hot?", "Colour of the sky?", "Plural of mouse?"],
                "completion": ["Katze", "4", "Paris", "cold", "blue", "mice"],
                "score": [0.98, 1.0, 0.99, 0.91, 0.87, 0.95],
            }
        )
        _text_tbl = wandb.Table(dataframe=_df)
        _text_tbl.add_column("rendered", [wandb.Html(f"<b>{p}</b><br/>→ <code>{c}</code>") for p, c in zip(_df.prompt, _df.completion)])
        _text_tbl.add_computed_columns(lambda ndx, row: {"completion_len": len(row["completion"]), "passed": row["score"] > 0.9})

        # Media table: images + audio + numbers per row
        _media_tbl = wandb.Table(columns=["id", "image", "audio", "n_pixels_square", "n_pixels_circle"])
        for _i in range(6):
            _img, _mask, _ = make_scene(seed=100 + _i)
            _tone = np.sin(2 * np.pi * (220 + 55 * _i) * np.linspace(0, 0.5, 11025))
            _media_tbl.add_data(_i, wandb.Image(_img), wandb.Audio(_tone, sample_rate=22050), int((_mask == 1).sum()), int((_mask == 2).sum()))

        _run.log({"tables/text": _text_tbl, "tables/media": _media_tbl})

        # MUTABLE: log, change, log again
        _mut = wandb.Table(columns=["step", "value"], log_mode="MUTABLE")
        for _s in range(5):
            _mut.add_data(_s, _s**2)
        _run.log({"tables/mutable": _mut})
        _mut.add_column("value_x10", [v * 10 for v in _mut.get_column("value")])
        _run.log({"tables/mutable": _mut})

        # INCREMENTAL: append rows at every step without re-uploading the whole table
        _inc = wandb.Table(columns=["step", "sample_text"], log_mode="INCREMENTAL")
        for _s in range(5):
            _inc.add_data(_s, f"generation at step {_s}: " + "lorem ipsum " * (_s + 1))
            _run.log({"tables/incremental": _inc})

        # Tables in an artifact, joined on a key
        _labels = wandb.Table(columns=["id", "label"], data=[[i, ["neg", "pos"][i % 2]] for i in range(6)])
        _art = wandb.Artifact("tour-tables", type="dataset")
        _art.add(_text_tbl, "predictions")
        _art.add(_labels, "labels")
        _art.add(wandb.JoinedTable(_text_tbl, _labels, "id"), "joined")
        _run.log_artifact(_art)

        tables_out = mo.vstack([link(_run), mo.md("Table contents, read back with `get_dataframe()`:"), mo.ui.table(_text_tbl.get_dataframe().drop(columns=["rendered"]))])
    tables_out
    return


@app.cell(hide_code=True)
def _(mo):
    btn_charts = mo.ui.run_button(label="▶ Run section 4")
    mo.vstack(
        [
            mo.md(r"""
    ## 4 · Charts & curves

    `wandb.plot.*` builds charts from a `wandb.Table` and uses the built-in **Vega-Lite presets**. Every chart is backed by a table, so you can open the data behind it and re-plot it in the UI.

    * Basic: `line`, `scatter`, `bar`, `histogram`, `line_series`
    * Evaluation: `confusion_matrix`, `pr_curve`, `roc_curve`
    * **Custom charts**: register your own Vega-Lite spec with `Api().create_custom_chart` and log data to it with `wandb.plot_table`
    """),
            btn_charts,
        ]
    )
    return (btn_charts,)


@app.cell
def _(ENTITY, MODE, btn_charts, gate, init, link, mo, np, wandb):
    gate(btn_charts)
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    _X, _y = make_classification(n_samples=1500, n_features=12, n_informative=6, n_classes=3, random_state=0)
    _Xtr, _Xte, _ytr, _yte = train_test_split(_X, _y, random_state=0)
    _clf = LogisticRegression(max_iter=500).fit(_Xtr, _ytr)
    _probs = _clf.predict_proba(_Xte)
    _names = ["red", "green", "blue"]

    with init(name="04-charts", group="charts", job_type="tour", tags=["tour", "charts"]) as _run:
        _xs = np.linspace(0, 4 * np.pi, 100)
        _line_tbl = wandb.Table(columns=["x", "y", "series"], data=[[x, np.sin(x + o), f"phase {o}"] for o in (0, 1, 2) for x in _xs])
        _sc_tbl = wandb.Table(columns=["feature_0", "feature_1"], data=_X[:400, :2].tolist())
        _bar_tbl = wandb.Table(columns=["class", "count"], data=[[_names[c], int((_y == c).sum())] for c in range(3)])
        _hist_tbl = wandb.Table(columns=["confidence"], data=[[p] for p in _probs.max(1)])

        _run.log(
            {
                "charts/line": wandb.plot.line(_line_tbl, "x", "y", stroke="series", title="Sine waves"),
                "charts/scatter": wandb.plot.scatter(_sc_tbl, "feature_0", "feature_1", title="Feature scatter"),
                "charts/bar": wandb.plot.bar(_bar_tbl, "class", "count", title="Class counts"),
                "charts/histogram": wandb.plot.histogram(_hist_tbl, "confidence", title="Prediction confidence"),
                "charts/line_series": wandb.plot.line_series(xs=_xs, ys=[np.sin(_xs), np.cos(_xs), np.sin(_xs) * np.cos(_xs)], keys=["sin", "cos", "sin·cos"], title="line_series", xname="x"),
                "eval/confusion_matrix": wandb.plot.confusion_matrix(probs=_probs, y_true=_yte, class_names=_names),
                "eval/pr_curve": wandb.plot.pr_curve(_yte, _probs, labels=_names),
                "eval/roc_curve": wandb.plot.roc_curve(_yte, _probs, labels=_names),
            }
        )

        # Any preset can be used directly with plot_table, e.g. the built-in line preset:
        _run.log({"charts/plot_table_preset": wandb.plot_table("wandb/line/v0", _line_tbl, {"x": "x", "y": "y", "stroke": "series"}, {"title": "Preset via plot_table"})})

        # Custom Vega-Lite chart: register the spec once, then reuse it from any run
        _custom_note = "Custom chart skipped (needs online mode)."
        if MODE == "online":
            _spec = {
                "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
                "title": "${string:title}",
                "data": {"name": "wandb"},
                "mark": {"type": "circle", "opacity": 0.7, "tooltip": True},
                "encoding": {
                    "x": {"field": "${field:x}", "type": "quantitative"},
                    "y": {"field": "${field:y}", "type": "quantitative"},
                    "size": {"field": "${field:size}", "type": "quantitative"},
                    "color": {"field": "${field:color}", "type": "nominal"},
                },
            }
            try:
                _api = wandb.Api()
                _chart_id = _api.create_custom_chart(
                    entity=ENTITY or _api.default_entity, name="tour-bubble-chart", display_name="Tour bubble chart", spec_type="vega2", access="private", spec=_spec
                )
            except Exception as e:  # already exists from an earlier run of the notebook
                _chart_id = f"{ENTITY or wandb.Api().default_entity}/tour-bubble-chart"
                print("create_custom_chart:", e)
            _bubble = wandb.Table(columns=["x", "y", "conf", "cls"], data=[[*_Xte[i, :2], _probs[i].max(), _names[_yte[i]]] for i in range(300)])
            _run.log({"charts/custom_bubble": wandb.plot_table(_chart_id, _bubble, {"x": "x", "y": "y", "size": "conf", "color": "cls"}, {"title": "Custom Vega bubble chart"})})
            _custom_note = f"Custom chart preset `{_chart_id}` logged."

        charts_out = mo.vstack([link(_run), mo.md(_custom_note)])
    charts_out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Shared data: an MNIST subset from 🤗 `datasets`

    Sections 5, 6 and 8 use this. We load it once here (10k training images, 2k test images) and keep it in memory as tensors.
    """)
    return


@app.cell
def _(np, torch):
    from datasets import load_dataset

    _ds = load_dataset("ylecun/mnist")
    _splits = {"train": _ds["train"].shuffle(seed=0).select(range(10_000)), "test": _ds["test"].select(range(2_000))}
    mnist_raw = {k: (np.stack([np.asarray(im) for im in s["image"]]), np.asarray(s["label"])) for k, s in _splits.items()}
    mnist = {}
    for _k, (_x, _y) in mnist_raw.items():
        mnist[f"x_{_k}"] = ((torch.tensor(_x, dtype=torch.float32) / 255.0 - 0.1307) / 0.3081).unsqueeze(1)
        mnist[f"y_{_k}"] = torch.tensor(_y)
    DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    {k: tuple(v.shape) for k, v in mnist.items()} | {"device": DEVICE}
    return DEVICE, mnist, mnist_raw


@app.cell
def _(DEVICE, F, math, mnist, nn, partial, torch):
    def build_model(arch, hidden, dropout):
        if arch == "cnn":
            return nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Flatten(), nn.Dropout(dropout), nn.Linear(32 * 7 * 7, hidden), nn.ReLU(), nn.Linear(hidden, 10),
            )
        return nn.Sequential(nn.Flatten(), nn.Linear(784, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 10))

    @torch.no_grad()
    def evaluate(model):
        model.eval()
        logits = model(mnist["x_test"].to(DEVICE)).cpu()
        y = mnist["y_test"]
        return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item(), logits.softmax(1)

    def fit(run, cfg, watch=False, on_epoch_end=None):
        """Train on the MNIST subset, logging per-step train metrics and per-epoch val metrics to `run`."""
        torch.manual_seed(cfg.get("seed", 0))
        model = build_model(cfg["arch"], cfg["hidden"], cfg["dropout"]).to(DEVICE)
        if watch:  # auto-logs gradient + parameter histograms and the model graph
            run.watch(model, log="all", log_freq=25, log_graph=True)
        make_opt = torch.optim.Adam if cfg["optimizer"] == "adam" else partial(torch.optim.SGD, momentum=0.9)
        opt = make_opt(model.parameters(), lr=cfg["lr"])
        x, y, bs = mnist["x_train"], mnist["y_train"], cfg["batch_size"]
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"] * math.ceil(len(x) / bs))

        run.define_metric("epoch")
        run.define_metric("val/*", step_metric="epoch")
        run.define_metric("val/acc", summary="max")
        run.define_metric("train/loss", summary="min")
        for epoch in range(cfg["epochs"]):
            model.train()
            perm = torch.randperm(len(x))
            for i in range(0, len(x), bs):
                xb, yb = x[perm[i : i + bs]].to(DEVICE), y[perm[i : i + bs]].to(DEVICE)
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                run.log({"train/loss": loss.item(), "train/acc": (logits.argmax(1) == yb).float().mean().item(), "train/lr": sched.get_last_lr()[0]})
            val_loss, val_acc, probs = evaluate(model)
            run.log({"epoch": epoch, "val/loss": val_loss, "val/acc": val_acc})
            if on_epoch_end:
                on_epoch_end(epoch, model, val_acc)
        return model, probs

    return build_model, fit


@app.cell(hide_code=True)
def _(mo):
    btn_artifacts = mo.ui.run_button(label="▶ Run section 5")
    mo.vstack(
        [
            mo.md(r"""
    ## 5 · Artifacts: versioned datasets & lineage

    Artifacts are versioned, deduplicated folders of files. They give you **reproducibility** (which data trained which model?) through a lineage graph.

    * `wandb.Artifact(name, type, description, metadata)`, then `add_file` / `add_dir` / `new_file` / `add(table, ...)` / `add_reference(uri)` (S3, GCS, HTTP or local files that are tracked but not uploaded)
    * Logging again with different content creates `v1`, `v2`, ... Aliases such as `latest`, `raw` or `production` point at specific versions.
    * `artifact.ttl` deletes the files automatically after a while
    * `run.use_artifact("name:alias")` records a run as a **consumer**, and `.download()` fetches the files
    """),
            btn_artifacts,
        ]
    )
    return (btn_artifacts,)


@app.cell
def _(
    MODE,
    WORKDIR,
    btn_artifacts,
    gate,
    init,
    link,
    mnist_raw,
    mo,
    np,
    timedelta,
    wandb,
):
    gate(btn_artifacts)
    DATASET_ARTIFACT = "mnist-subset"

    with init(name="05-dataset-v0", job_type="upload-dataset", group="artifacts", tags=["tour", "artifacts"]) as _run:
        _npz = WORKDIR / "mnist_subset.npz"
        np.savez_compressed(_npz, x_train=mnist_raw["train"][0], y_train=mnist_raw["train"][1], x_test=mnist_raw["test"][0], y_test=mnist_raw["test"][1])

        _art = wandb.Artifact(
            DATASET_ARTIFACT,
            type="dataset",
            description="10k/2k MNIST subset (raw uint8)",
            metadata={"source": "ylecun/mnist", "n_train": 10_000, "n_test": 2_000, "normalized": False},
        )
        _art.add_file(str(_npz))
        with _art.new_file("README.md") as _f:
            _f.write("# MNIST subset\nCreated by the W&B feature tour.\n")
        _preview = wandb.Table(columns=["image", "label"], data=[[wandb.Image(mnist_raw["train"][0][i]), int(mnist_raw["train"][1][i])] for i in range(50)])
        _art.add(_preview, "preview")  # browsable inside the artifact
        _art.add_reference(_npz.resolve().as_uri(), name="local_copy_reference")  # tracked by checksum, not uploaded
        _art.ttl = timedelta(days=90)
        _run.log_artifact(_art, aliases=["raw"])
        _v0 = link(_run)

    # A second, changed version: W&B stores only the files that differ
    with init(name="05-dataset-v1", job_type="preprocess", group="artifacts", tags=["tour", "artifacts"]) as _run:
        if MODE == "online":
            _run.use_artifact(f"{DATASET_ARTIFACT}:raw")  # lineage: raw → preprocess → normalized
        _norm = WORKDIR / "mnist_subset_normalized.npz"
        np.savez_compressed(_norm, x_train=(mnist_raw["train"][0] / 255.0).astype(np.float16), y_train=mnist_raw["train"][1])
        _art = wandb.Artifact(DATASET_ARTIFACT, type="dataset", metadata={"normalized": True})
        _art.add_file(str(_norm))
        _run.log_artifact(_art, aliases=["normalized"])
        _v1 = link(_run)

    # Consumer: download a specific version and use it
    _dl = "skipped (needs online mode)"
    if MODE == "online":
        with init(name="05-dataset-consumer", job_type="inspect-dataset", group="artifacts", tags=["tour", "artifacts"]) as _run:
            _a = _run.use_artifact(f"{DATASET_ARTIFACT}:raw")
            _dir = _a.download(root=str(WORKDIR / "downloaded"), skip_cache=False)
            _dl = f"`{_a.qualified_name}` (aliases {_a.aliases}, metadata {_a.metadata}) → `{_dir}`"

    artifacts_out = mo.vstack([_v0, _v1, mo.md(f"**Downloaded:** {_dl}")])
    artifacts_out
    return (DATASET_ARTIFACT,)


@app.cell(hide_code=True)
def _(mo):
    btn_torch = mo.ui.run_button(label="▶ Run section 6")
    mo.vstack(
        [
            mo.md(r"""
    ## 6 · PyTorch training, end to end

    * **Loss & accuracy curves**: per-step training metrics and per-epoch validation metrics (custom x-axis)
    * **Auto-instrumentation**: `run.watch(model, log="all", log_graph=True)` logs gradient and parameter histograms and the model graph
    * **System metrics**: sampled every second during training (look at the *System* panels)
    * **Profiler**: `wandb.profiler.torch_trace_handler()` uploads a PyTorch profiler trace
    * **Checkpoints**: a model artifact per epoch, with `best` / `latest` / `epoch-N` aliases
    * **Evaluation**: a prediction table with images and per-class scores, plus a confusion matrix, PR and ROC curves
    * **Model registry**: `run.link_model(...)` links the final model to a registry collection
    """),
            btn_torch,
        ]
    )
    return (btn_torch,)


@app.cell
def _(
    DATASET_ARTIFACT,
    DEVICE,
    F,
    MODE,
    WORKDIR,
    btn_torch,
    build_model,
    fit,
    gate,
    init,
    link,
    mnist,
    mnist_raw,
    mo,
    torch,
    wandb,
):
    gate(btn_torch)
    _cfg = {"arch": "cnn", "hidden": 128, "dropout": 0.2, "lr": 3e-3, "batch_size": 128, "epochs": 3, "optimizer": "adam", "seed": 0}

    with init(
        name="06-pytorch-mnist",
        job_type="train",
        group="pytorch",
        tags=["tour", "pytorch"],
        config=_cfg,
        settings=wandb.Settings(x_stats_sampling_interval=1.0),
    ) as _run:
        if MODE == "online":
            _run.use_artifact(f"{DATASET_ARTIFACT}:raw")  # dataset → this run → model, in the lineage graph

        # Profile a handful of steps; the trace shows up in the run (and as an artifact)
        _pm = build_model("cnn", 128, 0.0).to(DEVICE)
        _popt = torch.optim.SGD(_pm.parameters(), lr=0.01)
        with torch.profiler.profile(schedule=torch.profiler.schedule(wait=1, warmup=1, active=3), on_trace_ready=wandb.profiler.torch_trace_handler(), record_shapes=True) as _prof:
            for _i in range(5):
                _loss = F.cross_entropy(_pm(mnist["x_train"][:64].to(DEVICE)), mnist["y_train"][:64].to(DEVICE))
                _popt.zero_grad()
                _loss.backward()
                _popt.step()
                _prof.step()

        _best = {"acc": 0.0}

        def _checkpoint(epoch, model, val_acc):
            _path = WORKDIR / f"cnn_epoch{epoch}.pt"
            torch.save(model.state_dict(), _path)
            _aliases = ["latest", f"epoch-{epoch}"]
            if val_acc > _best["acc"]:
                _best["acc"] = val_acc
                _aliases.append("best")
            _ckpt = wandb.Artifact("mnist-cnn-checkpoint", type="model", metadata={"epoch": epoch, "val_acc": val_acc, **_cfg})
            _ckpt.add_file(str(_path))
            _run.log_artifact(_ckpt, aliases=_aliases)

        _model, _probs = fit(_run, _run.config, watch=True, on_epoch_end=_checkpoint)
        _run.unwatch(_model)

        # Prediction table: images + truth + prediction + per-class scores
        _preds = _probs.argmax(1)
        _ytest = mnist["y_test"]
        _tbl = wandb.Table(columns=["image", "label", "pred", "correct", *[f"p_{d}" for d in range(10)]])
        for _i in range(200):
            _tbl.add_data(wandb.Image(mnist_raw["test"][0][_i]), int(_ytest[_i]), int(_preds[_i]), bool(_ytest[_i] == _preds[_i]), *_probs[_i].tolist())
        _labels = [str(d) for d in range(10)]
        _run.log(
            {
                "eval/predictions": _tbl,
                "eval/confusion_matrix": wandb.plot.confusion_matrix(y_true=_ytest.tolist(), preds=_preds.tolist(), class_names=_labels),
                "eval/pr_curve": wandb.plot.pr_curve(_ytest.numpy(), _probs.numpy(), labels=_labels),
                "eval/roc_curve": wandb.plot.roc_curve(_ytest.numpy(), _probs.numpy(), labels=_labels),
            }
        )
        _run.summary["test/acc"] = float((_preds == _ytest).float().mean())

        # Final model: log it, then link it to the registry (needs a registry in your org)
        _final = WORKDIR / "cnn_final.pt"
        torch.save(_model.state_dict(), _final)
        _run.log_model(str(_final), name="mnist-cnn", aliases=["final"])
        _registry_note = ""
        if MODE == "online":
            try:
                _run.link_model(str(_final), registered_model_name="mnist-classifier")
                _registry_note = "Linked to the model registry as `mnist-classifier`."
            except Exception as e:
                _registry_note = f"Registry link skipped: `{e}`"

        torch_run_path = "/".join(_run.path) if isinstance(_run.path, (list, tuple)) else _run.path
        torch_out = mo.vstack([link(_run), mo.md(f"test accuracy **{_run.summary['test/acc']:.3f}**. {_registry_note}")])
    torch_out
    return (torch_run_path,)


@app.cell(hide_code=True)
def _(mo):
    btn_hf = mo.ui.run_button(label="▶ Run section 7")
    mo.vstack(
        [
            mo.md(r"""
    ## 7 · 🤗 Transformers integration (auto-instrumentation)

    With `TrainingArguments(report_to="wandb")`, the `Trainer` logs losses, learning rate, eval metrics, gradient norms, the config and system metrics, with no `run.log` calls in your code. Environment variables control the rest:

    * `WANDB_LOG_MODEL="end"` (or `"checkpoint"`) uploads the model as an artifact
    * `WANDB_WATCH="gradients" | "all"` turns on `run.watch`

    If a run is already active (here, from the `with init(...)` block), the Trainer logs into it, so we can add our own **text prediction table** to the same run.
    Model: BERT-Tiny, `google/bert_uncased_L-2_H-128_A-2` (4M params), on an SST-2 subset.
    """),
            btn_hf,
        ]
    )
    return (btn_hf,)


@app.cell
def _(MODE, WORKDIR, btn_hf, gate, init, link, np, os, wandb):
    gate(btn_hf)
    from datasets import load_dataset as _load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

    os.environ["WANDB_LOG_MODEL"] = "end" if MODE == "online" else "false"
    os.environ["WANDB_WATCH"] = "gradients"

    _ckpt = "google/bert_uncased_L-2_H-128_A-2"  # BERT-Tiny
    _tok = AutoTokenizer.from_pretrained(_ckpt)
    _sst = _load_dataset("stanfordnlp/sst2")
    _train = _sst["train"].shuffle(seed=0).select(range(4000))
    _val = _sst["validation"]
    _enc = lambda b: _tok(b["sentence"], truncation=True, padding="max_length", max_length=64)
    _train_t, _val_t = _train.map(_enc, batched=True), _val.map(_enc, batched=True)

    def _metrics(p):
        return {"accuracy": float((np.argmax(p.predictions, -1) == p.label_ids).mean())}

    with init(name="07-hf-bert-tiny-sst2", job_type="finetune", group="transformers", tags=["tour", "transformers"]) as _run:
        _trainer = Trainer(
            model=AutoModelForSequenceClassification.from_pretrained(_ckpt, num_labels=2),
            args=TrainingArguments(
                output_dir=str(WORKDIR / "hf"),
                report_to="wandb",
                run_name="07-hf-bert-tiny-sst2",
                num_train_epochs=2,
                learning_rate=5e-4,
                per_device_train_batch_size=32,
                per_device_eval_batch_size=128,
                eval_strategy="steps",
                eval_steps=50,
                logging_steps=10,
                save_strategy="no",
            ),
            train_dataset=_train_t,
            eval_dataset=_val_t,
            compute_metrics=_metrics,
        )
        _trainer.train()

        _out = _trainer.predict(_val_t.select(range(100)))
        _p = np.exp(_out.predictions) / np.exp(_out.predictions).sum(-1, keepdims=True)
        _text_tbl = wandb.Table(columns=["sentence", "label", "pred", "p_positive", "correct"])
        for _s, _l, _pp in zip(_val["sentence"][:100], _val["label"][:100], _p):
            _text_tbl.add_data(_s, ["negative", "positive"][_l], ["negative", "positive"][int(_pp.argmax())], float(_pp[1]), bool(_l == _pp.argmax()))
        _run.log({"eval/text_predictions": _text_tbl})
        hf_out = link(_run)
    hf_out
    return


@app.cell(hide_code=True)
def _(mo):
    btn_sweep = mo.ui.run_button(label="▶ Run section 8")
    sweep_count = mo.ui.slider(2, 30, value=6, label="Sweep runs", show_value=True)
    mo.vstack(
        [
            mo.md(r"""
    ## 8 · Sweeps: hyperparameter search

    1. Describe the search space and strategy (`grid`, `random` or `bayes`) in a dict or YAML file
    2. `wandb.sweep(config)` registers it and returns a `sweep_id`. The W&B server runs the search.
    3. `wandb.agent(sweep_id, function, count)` asks the server for configurations and trains on each. Run agents on as many machines as you like, or from the CLI: `wandb sweep sweep.yaml` and then `wandb agent <id>`.

    `early_terminate` (hyperband) stops poor runs early. The sweep page shows **parallel coordinates** and **parameter importance** automatically.
    """),
            mo.hstack([sweep_count, btn_sweep], justify="start"),
        ]
    )
    return btn_sweep, sweep_count


@app.cell
def _(ENTITY, PROJECT, btn_sweep, fit, gate, mo, sweep_count, wandb):
    gate(btn_sweep, needs_online=True)

    sweep_config = {
        "name": "mnist-mlp-bayes",
        "method": "bayes",
        "metric": {"name": "val/acc", "goal": "maximize"},
        "parameters": {
            "arch": {"value": "mlp"},
            "epochs": {"value": 4},
            "lr": {"distribution": "log_uniform_values", "min": 1e-4, "max": 1e-1},
            "batch_size": {"values": [32, 64, 128, 256]},
            "hidden": {"values": [32, 64, 128, 256]},
            "dropout": {"distribution": "uniform", "min": 0.0, "max": 0.5},
            "optimizer": {"values": ["adam", "sgd"]},
        },
        "early_terminate": {"type": "hyperband", "min_iter": 1, "eta": 2},
    }
    sweep_id = wandb.sweep(sweep_config, project=PROJECT, entity=ENTITY)

    def _train_one():
        # The agent fills in run.config with this trial's hyperparameters
        with wandb.init(tags=["tour", "sweep"], group="sweep") as run:
            fit(run, run.config)

    wandb.agent(sweep_id, function=_train_one, count=sweep_count.value, project=PROJECT, entity=ENTITY)

    _sweep = wandb.Api().sweep(f"{ENTITY or wandb.Api().default_entity}/{PROJECT}/{sweep_id}")
    _best = _sweep.best_run()
    mo.md(f"""
    ✅ Sweep [{sweep_id}]({_sweep.url}): {len(_sweep.runs)} runs.
    Best run **{_best.name}**: val/acc = {_best.summary.get('val/acc', float('nan')):.4f} with
    `{ {k: v for k, v in _best.config.items() if k in sweep_config['parameters']} }`
    """)
    return (sweep_id,)


@app.cell(hide_code=True)
def _(mo):
    btn_tb = mo.ui.run_button(label="▶ Run section 9")
    mo.vstack(
        [
            mo.md(r"""
    ## 9 · TensorBoard sync

    Existing TensorBoard code needs one change: `wandb.init(sync_tensorboard=True)` **before** you create the `SummaryWriter`. Scalars, histograms and images are mirrored to W&B, and the raw event files are uploaded too.
    """),
            btn_tb,
        ]
    )
    return (btn_tb,)


@app.cell
def _(WORKDIR, btn_tb, gate, init, link, np):
    gate(btn_tb)
    from torch.utils.tensorboard import SummaryWriter

    with init(name="09-tensorboard", sync_tensorboard=True, group="tensorboard", job_type="tour", tags=["tour", "tensorboard"]) as _run:
        _writer = SummaryWriter(log_dir=str(WORKDIR / "tb" / _run.id))
        _rng = np.random.default_rng(0)
        for _s in range(100):
            _writer.add_scalar("tb/loss", np.exp(-_s / 25) + 0.03 * _rng.random(), _s)
            _writer.add_scalar("tb/acc", 1 - np.exp(-_s / 30), _s)
            if _s % 20 == 0:
                _writer.add_histogram("tb/weights", _rng.normal(0, 1 + _s / 50, 1000), _s)
                _writer.add_image("tb/noise", _rng.random((3, 32, 32)), _s)
        _writer.close()
        tb_out = link(_run)
    tb_out
    return


@app.cell(hide_code=True)
def _(mo):
    btn_life = mo.ui.run_button(label="▶ Run section 10")
    mo.vstack(
        [
            mo.md(r"""
    ## 10 · Run lifecycle: resume, rewind, fork, groups, offline

    * **Resume**: `wandb.init(id=..., resume="must" | "allow")` continues a crashed or preempted run, and `run.mark_preempting()` tells W&B the job is about to be killed
    * **Rewind**: `resume_from="<id>?_step=N"` truncates the history back to step N and continues from there
    * **Fork**: `fork_from="<id>?_step=N"` starts a new run that branches off an existing run at step N

      Rewind and fork may need to be enabled for your account; this section reports it if they aren't.
    * **Groups**: `group=` and `job_type=` bundle related runs (cross-validation folds, distributed workers) and aggregate them in charts
    * **Offline**: `mode="offline"` writes everything locally; `wandb sync <dir>` uploads it later
    """),
            btn_life,
        ]
    )
    return (btn_life,)


@app.cell
def _(MODE, btn_life, gate, init, mo, np, subprocess, sys, wandb):
    gate(btn_life)
    import time as _time
    from uuid import uuid4 as _uuid4
    _notes = []
    _rid = _uuid4().hex[:8]

    with init(id=_rid, name="10-resumable", group="lifecycle", tags=["tour", "lifecycle"]) as _run:
        for _s in range(50):
            _run.log({"metric": np.sin(_s / 8)})
    if MODE == "online":
        # The server ingests history asynchronously: resuming before that finishes would restart at step 0.
        _api_run = wandb.Api().run(f"{_run.entity}/{_run.project}/{_rid}")
        for _ in range(120):
            if _api_run.lastHistoryStep >= 49:
                break
            _time.sleep(1)
    with init(id=_rid, resume="must" if MODE == "online" else "allow") as _run:
        for _s in range(50, 100):
            _run.log({"metric": np.sin(_s / 8)})
        _notes.append(f"resumed `{_rid}` (resumed={_run.resumed}), now at step {_run.step}")

    if MODE == "online":
        for _label, _kw in [("fork", {"fork_from": f"{_rid}?_step=40", "name": "10-forked"}), ("rewind", {"resume_from": f"{_rid}?_step=70"})]:
            try:
                with init(group="lifecycle", tags=["tour", "lifecycle", _label], **_kw) as _run:
                    for _s in range(_run.step, _run.step + 40):
                        _run.log({"metric": 0.5 * np.cos(_s / 8)})
                _notes.append(f"{_label}: ok, run `{_run.id}`")
            except Exception as e:
                _notes.append(f"{_label}: not available for this account ({type(e).__name__}: {e})")

    # Cross-validation style group
    _group = f"cv-{_uuid4().hex[:8]}"
    for _fold in range(3):
        with init(name=f"10-cv-fold{_fold}", group=_group, job_type="fold", tags=["tour", "lifecycle", "cv"], config={"fold": _fold}) as _run:
            for _s in range(30):
                _run.log({"cv/acc": 1 - np.exp(-_s / (8 + 2 * _fold)) + 0.02 * np.random.rand()})
    _notes.append(f"3 runs in group `{_group}`")

    # Offline run, then sync it
    with init(name="10-offline", mode="offline", group="lifecycle", tags=["tour", "lifecycle", "offline"]) as _run:
        for _s in range(20):
            _run.log({"offline/value": _s**0.5})
        _offline_dir = _run.settings.sync_dir
    if MODE == "online":
        _res = subprocess.run([sys.executable, "-m", "wandb", "sync", _offline_dir], capture_output=True, text=True)
        _notes.append(f"`wandb sync {_offline_dir}` → exit {_res.returncode}")
    else:
        _notes.append(f"offline run saved in `{_offline_dir}`")

    mo.md("\n".join(f"* {n}" for n in _notes))
    return


@app.cell(hide_code=True)
def _(mo):
    btn_api = mo.ui.run_button(label="▶ Run section 11")
    mo.vstack(
        [
            mo.md(r"""
    ## 11 · Public API: analysis from code

    `wandb.Api()` reads (and edits) everything in W&B: runs, configs, summaries, full **history** and **system metrics** as dataframes, files, artifacts and sweeps. Use it for custom analysis, exports or CI checks. Below, the section 6 run's metrics are pulled back into the notebook and plotted with Plotly.
    """),
            btn_api,
        ]
    )
    return (btn_api,)


@app.cell
def _(
    ENTITY,
    PROJECT,
    btn_api,
    gate,
    go,
    mo,
    pd,
    torch_run_path,
    wandb,
):
    gate(btn_api, needs_online=True)
    api = wandb.Api()
    _path = f"{ENTITY or api.default_entity}/{PROJECT}"

    _runs = api.runs(_path, filters={"tags": {"$in": ["tour"]}}, order="-created_at")
    runs_df = pd.DataFrame(
        [
            {"name": r.name, "state": r.state, "group": r.group, "job_type": r.job_type, "tags": ", ".join(r.tags), "val/acc": r.summary.get("val/acc"), "runtime_s": r.summary.get("_runtime"), "url": r.url}
            for r in _runs
        ]
    )

    _r = api.run(torch_run_path)
    _hist = _r.history(keys=["train/loss", "train/acc"], samples=1000)
    _sys = _r.history(stream="system", samples=500)

    _fig = go.Figure()
    _fig.add_scatter(x=_hist["_step"], y=_hist["train/loss"], name="train/loss")
    _fig.add_scatter(x=_hist["_step"], y=_hist["train/acc"], name="train/acc", yaxis="y2")
    _fig.update_layout(title=f"{_r.name}: pulled back via wandb.Api", yaxis2={"overlaying": "y", "side": "right"}, height=350)

    # Edit a finished run after the fact
    if "analyzed-via-api" not in _r.tags:
        _r.tags.append("analyzed-via-api")
    _r.summary["api/loss_auc"] = float(_hist["train/loss"].mean())
    _r.update()

    _files = [f.name for f in _r.files()][:15]
    _arts = [f"{a.name} ({a.type})" for a in _r.logged_artifacts()]

    mo.vstack(
        [
            mo.md(f"### {len(runs_df)} tour runs in `{_path}`"),
            mo.ui.table(runs_df, page_size=8),
            mo.ui.plotly(_fig),
            mo.md(f"**System metric columns** ({_sys.shape[0]} samples): `{[c for c in _sys.columns if not c.startswith('_')][:12]}` …"),
            mo.md(f"**Files:** `{_files}`  \n**Logged artifacts:** `{_arts}`"),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    btn_report = mo.ui.run_button(label="▶ Run section 12")
    mo.vstack(
        [
            mo.md(r"""
    ## 12 · Reports API

    `wandb-workspaces` builds **W&B Reports** (shareable, live dashboards with prose) from code: headings, text, code blocks and panel grids with line plots, scatter plots, parallel coordinates, parameter importance and media browsers. Each panel grid is bound to a set of runs.
    """),
            btn_report,
        ]
    )
    return (btn_report,)


@app.cell
def _(ENTITY, PROJECT, btn_report, gate, mo, sweep_id, wandb):
    gate(btn_report, needs_online=True)
    import wandb_workspaces.reports.v2 as wr

    _entity = ENTITY or wandb.Api().default_entity
    _report = wr.Report(
        project=PROJECT,
        entity=_entity,
        title="W&B feature tour: summary",
        description="Generated from the marimo notebook with wandb-workspaces.",
        blocks=[
            wr.TableOfContents(),
            wr.H1("Training"),
            wr.P("Loss curves and system usage of the PyTorch CNN run."),
            wr.PanelGrid(
                runsets=[wr.Runset(_entity, PROJECT, "PyTorch", filters="Name == '06-pytorch-mnist'")],
                panels=[
                    wr.LinePlot(title="Train loss", x="Step", y=["train/loss"], smoothing_factor=0.6),
                    wr.LinePlot(title="Val accuracy", x="epoch", y=["val/acc"]),
                    wr.MediaBrowser(media_keys=["media/scenes"]),
                ],
            ),
            wr.H1(f"Sweep `{sweep_id}`"),
            wr.PanelGrid(
                runsets=[wr.Runset(_entity, PROJECT, "Sweep", filters=f"Sweep == '{sweep_id}'")],
                panels=[
                    wr.ParallelCoordinatesPlot(
                        columns=[wr.ParallelCoordinatesPlotColumn(metric=wr.Config(k)) for k in ("lr", "batch_size", "hidden", "dropout")]
                        + [wr.ParallelCoordinatesPlotColumn(metric=wr.SummaryMetric("val/acc"))]
                    ),
                    wr.ParameterImportancePlot(with_respect_to="val/acc"),
                    wr.ScatterPlot(title="lr vs val/acc", x=wr.Config("lr"), y=wr.SummaryMetric("val/acc")),
                ],
            ),
            wr.H1("How this was made"),
            wr.CodeBlock(code=["report = wr.Report(project=..., blocks=[...])", "report.save()"], language="python"),
        ],
    )
    _report.save()
    mo.md(f"✅ Report saved → [{_report.url}]({_report.url})")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 🧭 Beyond this notebook

    | Feature | Pointer |
    |---|---|
    | **Weave** (LLM tracing, evals, prompt versioning) | `pip install weave`; `weave.init(project)` then `@weave.op` on functions |
    | **Launch** (queue runs on k8s / SageMaker / Vertex) | `wandb launch` / `wandb.Api().create_run_queue` |
    | **Automations** (webhooks/Slack on new artifact alias, metric thresholds) | `wandb.Api().create_automation(...)` or the UI |
    | **Registry** (org-wide model & dataset registry) | `run.link_artifact(art, "wandb-registry-model/<collection>")`, `Api().registries()` |
    | **Workspaces API** (save saved-views / workspace layouts from code) | `wandb_workspaces.workspaces` |
    | **Other integrations** | Lightning `WandbLogger`, Keras `WandbMetricsLogger`, XGBoost/LightGBM callbacks, `wandb.sklearn`, Ultralytics, OpenAI, … |
    | **Distributed training** | log from rank 0, or `mode="shared"` / grouped runs per rank |
    | **CLI** | `wandb login`, `wandb sync`, `wandb sweep`, `wandb agent`, `wandb artifact get`, `wandb offline/online` |
    """)
    return


if __name__ == "__main__":
    app.run()
