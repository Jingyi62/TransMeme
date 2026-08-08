# TransMeme

Cross-cultural Chinese–English meme transcreation with a multi-agent workflow.

## Install

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
cp .env.example .env
```

Keep credentials in `.env` or environment variables. Do not put keys directly
in source files.

## Configuration

The default `.env.example` is ready to edit. The main settings are:

| Variable | Purpose | Default |
| --- | --- | --- |
| `DASHSCOPE_API_KEY` | DashScope text, vision, and image API key | empty |
| `VLM_MODEL` | Meme/image understanding model | `qwen3-vl-plus` |
| `TEXT_LLM_MODEL` | Coordinator, cultural adapter, and Critic model | `qwen3-max` |
| `IMAGE_EDIT_MODEL` | Image execution model | `qwen-image-2.0` |
| `REWRITER_API_BASE` | Optional OpenAI-compatible text endpoint | empty |
| `REWRITER_API_KEY` | Optional endpoint key | empty |
| `REWRITER_MODEL` | Rewriter model alias | `Qwen3-8B` |
| `REWRITER_VARIANT` | `a1`, `m`, or `a2` when using `run.py` | `a1` |
| `OUTPUT_DIR` | Output directory | `outputs/` |
| `LOG_LEVEL` | Logging level | `INFO` |

To change a model or endpoint, edit `.env`, export the variable in the shell,
or use the command-line override where one is provided. Empty API variables
are valid for mock runs but required for real inference.

## Run one image

### Simple entrypoint

```bash
python run.py path/to/meme.png \
  --source-culture zh \
  --target-culture en \
  --rewriter-variant a1
```

`--rewriter-variant` accepts:

- `a1`: open text-endpoint workflow;
- `m`: full multi-agent workflow;
- `a2`: closed Qwen3-Max text workflow.

Useful options:

```text
--caption TEXT                  provide source text instead of OCR
--sample-id ID                  choose the output sample ID
--mock                          offline control-flow run
--skip-vision                   skip image execution (diagnostic only)
--debug                         save intermediate plans
--disable-critic-loop           disable Critic scoring/revision
--disable-routing               disable Coordinator routing
--disable-cultural-planning     disable cultural planning
```

### Checked M/A1 entrypoint

`transcreate_image.py` exposes the same workflow with explicit system and
service overrides:

```bash
python scripts/transcreate_image.py path/to/meme.png \
  --system baseline \
  --source-culture zh \
  --target-culture en

python scripts/transcreate_image.py path/to/meme.png \
  --system m \
  --source-culture zh \
  --target-culture en \
  --rewriter-api-base http://127.0.0.1:8000/v1 \
  --rewriter-model Qwen3-8B
```

Available overrides include `--caption`, `--sample-id`, `--env-file`,
`--rewriter-api-base`, `--rewriter-model`, `--output-dir`, `--debug`, `--skip-vision`,
`--disable-critic-loop`, `--disable-routing`, and
`--disable-cultural-planning`.

Each successful run writes an output image and `plan.json` under the selected
output directory and prints a `TRANSMEME_RESULT=...` record.

## Run a selected workflow

`run_experiment.py` accepts the workflow labels `M`, `A1`, `A2`, `A3`,
`A4`, `B1`, `B2`, and `B3`:

```bash
python scripts/run_experiment.py \
  --system M \
  --image path/to/meme.png \
  --source-culture zh \
  --target-culture en \
  --output-dir outputs
```

For a text manifest, use one image path per line:

```bash
python scripts/run_experiment.py \
  --system M \
  --manifest paths.txt \
  --source-culture zh \
  --target-culture en \
  --workers 4 \
  --run-name m_batch
```

Common options are `--caption`, `--sample-id`, `--output-dir`, `--workers`,
`--run-name`, `--skip-vision`, and `--mock`. B3 additionally accepts
`--reference-output` for a paired reference image.

Run `python scripts/run_experiment.py --help` for the complete option list.

## Annotation UI

The UI uses a local annotation dataset containing the source image and the
candidate outputs. Build it from a local asset directory, then start
the server:

```bash
python scripts/run_annotation_ui.py \
  --assets-root /path/to/assets \
  --output-dir annotation_ui/results \
  --host 127.0.0.1 \
  --port 8765
```

Or provide an already-built dataset JSON:

```bash
python scripts/run_annotation_ui.py \
  --dataset path/to/annotation_dataset.json
```

Open `http://127.0.0.1:8765`, enter an annotator ID, and score each candidate
on the four displayed dimensions. Drafts and exports are written below the
chosen `--output-dir`.

## Offline checks

```bash
python run.py path/to/meme.png \
  --caption 'test meme' \
  --source-culture en \
  --target-culture zh \
  --mock \
  --skip-vision

python -m pytest -q
```

## Results bundle

The result bundle is at
`results/m_transmeme_1000/` and contains 500 `ch_to_en` and 500 `en_to_zh`
outputs, together with `records.json` and `manifest.json`. The image files
are configured for Git LFS.

Use `--help` on any script for the complete option list.
