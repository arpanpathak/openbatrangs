# Google Colab & Cloud GPU Launchers

Run **openBatarangs** on a Google Colab GPU (or any Linux NVIDIA GPU) with a single command. Every script detects your GPU VRAM and compute capability, installs `openbatrangs` and `vLLM`, starts a detached vLLM server with prefix caching and the reasoning parser (tool calling uses openBatarangs' native LL(1) `<calls>` grammar with no server-side tool parser required), and drops you straight into the terminal UI.

## Quick Start (Colab Terminal)

1. In Google Colab, select **Runtime -> Change runtime type -> GPU** (L4, A100, H100, or G4; T4 16 GB is supported by `gdg_gemma31b_demo.sh`).
2. Open the **Terminal** panel at the bottom-left of Colab (or start a `colab-xterm` cell).
3. Paste one command:

**Option A: Tigress Cub v2.1 (recommended for agentic coding and systems work, 24 GB+ GPU)**

```bash
curl -fsSL https://raw.githubusercontent.com/arpanpathak/openbatrangs/main/colab/tigress_cub_demo.sh | bash
```

**Option B: Stock Gemma 4 (all GPUs including free T4 16 GB, or dense 31B on 40-96 GB)**

```bash
curl -fsSL https://raw.githubusercontent.com/arpanpathak/openbatrangs/main/colab/gdg_gemma31b_demo.sh | bash
```

To clone and work inside a specific GitHub repository automatically, pass the repo URL after `--`:

```bash
curl -fsSL https://raw.githubusercontent.com/arpanpathak/openbatrangs/main/colab/tigress_cub_demo.sh | bash -s -- https://github.com/arpanpathak/openbatrangs
```

## When to Use Which Script

| File | Model | Best For | Minimum GPU |
| :--- | :--- | :--- | :--- |
| [`tigress_cub_demo.sh`](tigress_cub_demo.sh) | **Tigress Cub v2.1** (26B-A4B MoE, SFT + DPO fine-tune) | Fast, concise chain-of-thought, deterministic tool calling, systems engineering, and multi-hardware precision auto-selection (NVFP4 / FP8 / BF16) | 24 GB (L4, RTX 4090, A100, H100, G4) |
| [`gdg_gemma31b_demo.sh`](gdg_gemma31b_demo.sh) | **Stock Gemma 4** (12B / 26B-A4B / 31B dense) | Free-tier T4 16 GB runtimes, or running the dense 31B base checkpoint on A100/H100/G4 | 16 GB (T4, V100, L4, A100, H100, G4) |
| [`openbatrangs.ipynb`](openbatrangs.ipynb) | Ollama (`gemma4:12b` / `gemma4:26b`) | Step-by-step notebook cell walkthrough without using the interactive terminal UI | 16 GB (T4+) |

## GPU Auto-Selection (`tigress_cub_demo.sh`)

| Detected GPU | Selected Hugging Face Checkpoint | Precision | Context Window | Speculative Decoding |
| :--- | :--- | :--- | :--- | :--- |
| Blackwell (G4 96 GB, B200, RTX 50-series) | `arpanpathak/tigress_cub` | Selective NVFP4 (17.6 GiB) | 262,144 | MTP-5 |
| H100 80 GB (`sm_90`) | `arpanpathak/tigress_cub-FP8` | Selective FP8 (~28 GiB) | 262,144 | MTP-3 |
| A100 80 GB (`sm_80`) | `arpanpathak/tigress_cub-BF16` | Full BF16 (~49 GiB) | 131,072 | MTP-3 |
| A100 40 GB / L40S / A6000 48 GB | `arpanpathak/tigress_cub-FP8` | Selective FP8 (~28 GiB) | 65,536 | MTP-3 |
| L4 24 GB / RTX 4090 24 GB | `arpanpathak/tigress_cub` | NVFP4 Marlin (17.6 GiB) | 32,768 | MTP-3 |

## What to Expect

1. **GPU detection (~1s):** prints the detected GPU name, VRAM, compute capability, and chosen precision tier.
2. **openBatarangs install (~5s):** downloads the SHA-256 verified release binary to `~/.local/bin/openbatrangs` and writes `~/.config/openbatrangs/config.toml` pointing to `http://127.0.0.1:8000/v1`.
3. **vLLM install (2-4 min on a fresh Colab runtime):** skipped automatically if `vllm` is already installed.
4. **Model download and startup (1-3 min):** downloads weights from Hugging Face, captures CUDA graphs, and prints live progress lines every 10 seconds (full log at `/content/vllm-tigress-cub.log`).
5. **Interactive TUI launch:** once `/v1/models` responds `200 OK`, `openbatrangs` opens directly in `/content/project` (or your cloned repo) connected to `tigress_cub`. Subsequent runs reuse the already-running vLLM server immediately.

## Notebook Cell Mode & Overrides

In a standard Colab notebook cell (no interactive TTY), set `OPENBATRANGS_NO_TUI=1` to start vLLM in the background and run one-shot tasks:

```bash
!OPENBATRANGS_NO_TUI=1 curl -fsSL https://raw.githubusercontent.com/arpanpathak/openbatrangs/main/colab/tigress_cub_demo.sh | bash
!openbatrangs --no-sandbox --no-update-check --openai-url http://127.0.0.1:8000/v1 --model tigress_cub --cwd /content/project "Explain this repository"
```

Useful environment variables:

- `MODEL_OVERRIDE=...`: force a specific Hugging Face repo (e.g., `arpanpathak/tigress_cub-FP8`).
- `MAX_MODEL_LEN=...`: override the context window (e.g., `65536`).
- `DISABLE_MTP=1`: disable MTP speculative decoding if you want maximum KV-cache headroom.
- `HF_TOKEN=...`: set if Hugging Face rate-limits anonymous downloads.
