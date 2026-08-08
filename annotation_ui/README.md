# Meme Annotation UI

This local web UI presents a source meme and four anonymized candidates (M,
B1, B2, B3), records four 1–5 scores and a ranking, autosaves drafts, and
exports JSON/JSONL/XLSX.

## Start with local assets

Use this layout:

```text
assets/
  ch_to_en/<sample_id>/{source,M,B1,B2,B3}.png
  en_to_zh/<sample_id>/{source,M,B1,B2,B3}.png
```

Build the dataset and start the UI:

```bash
python scripts/build_annotation_dataset.py --assets-root /path/to/assets
python scripts/run_annotation_ui.py --assets-root /path/to/assets
```

Alternatively, pass an existing dataset JSON:

```bash
python scripts/run_annotation_ui.py --dataset annotation_ui/runtime_dataset.json
```

Open `http://127.0.0.1:8765`. Use a fresh output directory after changing the
dataset. The server binds to localhost by default and validates image paths
before serving them.

Results are written below `annotation_ui/results/` by default:

- `state.json`: resumable state and blind mappings
- `submissions/`: per-sample JSON records
- `exports/`: JSONL exports
- `excel/`: spreadsheet exports

The asset directory determines the queues and candidates shown by the UI.
