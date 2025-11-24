# Scripts

This directory contains helper scripts for running LLaMA-Factory utilities in this repo.

## `run_web_demo.sh`

Start the Gradio Web UI for LLaMA-Factory:

```bash
bash scripts/run_web_demo.sh
```

The script:

- Switches to the repo root.
- Launches `python src/webui.py`, which runs the official LLaMA-Factory Web UI.
- Forwards any extra arguments you pass to the underlying Python process.
