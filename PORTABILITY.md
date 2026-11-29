# Portability changes in this export

The code in this folder is the code that trained and evaluated the final model. Only these changes were made
so that it runs on another machine. None of them changes training, the models or the evaluation results.

1. **Relative data paths.** The original manifests (`splits*/**.csv`) stored absolute paths on the training
   VM. In the export, every path is relative to the data root, e.g. `fulldata/data/DEU/test/images/<tile>.png`.
   `rsmuca/data.py::read_manifest` resolves relative `image` / `mask` paths against `$RSMUCA_DATA_ROOT`
   (default: this folder) and leaves absolute paths as they are:

```diff
--- a/rsmuca/data.py
+++ b/rsmuca/data.py
@@ -1,2 +1,10 @@
     with open(path, newline="") as fh:
-        return list(csv.DictReader(fh))
+        recs = list(csv.DictReader(fh))
+    # finalcode export: manifests store image/mask paths relative to the data root
+    # ($RSMUCA_DATA_ROOT, default: the project root); absolute paths are used unchanged.
+    base = Path(os.environ.get("RSMUCA_DATA_ROOT") or Path(__file__).resolve().parents[1])
+    for r in recs:
+        for k in ("image", "mask"):
+            if r.get(k) and not Path(r[k]).is_absolute():
+                r[k] = str(base / r[k])
+    return recs
```

2. **Checkpoint loading without the pretrained backbones.** `scripts/evaluate.py::load_trained` (also used by
   `predict.py` and `benchmark_efficiency.py`) calls `rsmuca/offline.py::build_for_inference`. If the
   pretrained weights are present, this is the original `build_model`. Otherwise it builds the same
   architecture from the bundled `config.json` and loads the trained checkpoint strictly. The pretrained
   weights are needed **only for training**:

```diff
--- a/scripts/evaluate.py
+++ b/scripts/evaluate.py
@@ -1 +1,3 @@
-    model = build_model({**cfg["model"], "grad_checkpointing": False}, num_classes, PROJECT_ROOT)
+    # finalcode export: identical to build_model when the pretrained backbone is present; otherwise
+    # the same architecture is built from the bundled config.json (weights come from the checkpoint)
+    model = build_for_inference(cfg["model"], num_classes, PROJECT_ROOT)
```

3. **No hard-coded machine paths.**
   - In the notebooks and notebook builders, `ROOT` is `$RSMUCA_ROOT` (default: the current directory) and the
     Python interpreter is `$RSMUCA_PYTHON` (default: the running interpreter). Originally these were a
     fixed home directory and `.venv-final/bin/python`.
   - In logs, executed-notebook outputs and result JSONs, the original project directory is shown as
     `<PROJECT_ROOT>` and the home directory as `<HOME>`.

4. **New, additive files** (not used by training):
   - `rsmuca/offline.py`: inference loading and weights-only export.
   - `rsmuca/visualize.py`: overlays, error maps and per-tile metrics.
   - `scripts/make_v2_inference_examples.py`: the qualitative examples.
   - `scripts/export_finalcode.py`, `scripts/finalcode_docs.py`: this export.
   - `tests/test_offline.py`.

5. **Checkpoints are weights only.** `checkpoints/*.pt` contain `model` (the selected weights, wrapper-free
   keys) plus metadata (`step`, `best_metric`, `val`, `config`, `class_names`, ...). The optimizer, AMP-scaler
   and RNG state, the Student's EMA copy and the training-only modules (feature projector, CTSA) were
   removed. Training cannot be *resumed* from them, but they reproduce every reported prediction and metric.
