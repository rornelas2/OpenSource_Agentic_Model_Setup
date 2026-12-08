# Open-weight coding agents on HPC Clusters

Run an open-weight model on a Slurm GPU cluster, serve it through a local API,
and use OpenCode or Codex CLI to read code, edit files, and run tests. You need
a cluster account with GPU access and basic familiarity with a terminal.

**Inkling 2 Mini is the recommended default for coding.** Thinking Machines
Lab reports 79.2% on SWE-bench Verified and 48.2% on DeepSWE v1.1, ahead of
Muse Glimmer and Gemma 4 31B in its published comparisons. The local pilots
cover Gemma and Muse. [Inkling evaluations](https://huggingface.co/thinkingmachines/Inkling-2-Mini#5-evaluations)

| GPUs available on one node | Inkling default context | Other options |
|---|---:|---|
| One 80 GB or larger GPU, including an A100 80 GB | **262,144** | Gemma BF16 or Muse BF16 at 32K on an 80 GB A100 |
| Two matching 40 GB or 48 GB GPUs | **262,144** | Quantized Muse GGUF or Gemma QAT at 128K |
| One smaller compatible GPU with at least 32 GB | **32,768** | Quantized Muse GGUF or Gemma QAT at 32K on a 40 GB or 48 GB card |

## Contents

- [Quickstart with Inkling 2 Mini](#1-log-in-and-open-the-tutorial)
  - [UC Merced Pinnacles example](#uc-merced-pinnacles-example)
  - [Install Inkling and OpenCode](#2-install-inkling-2-mini-and-opencode)
  - [Start the model server](#3-start-the-model-server)
  - [Open a shell on the serving node](#4-open-a-shell-on-the-serving-node)
  - [Send a request to the model](#5-send-a-request-to-the-model)
  - [Run the OpenCode coding exercise](#6-run-the-opencode-coding-exercise)
  - [Use the agent in your own project](#7-use-the-agent-in-your-own-project)
    - [Thinking levels](#changing-thinking-levels-in-either-harness)
    - [OpenCode tool approvals](#asking-for-fewer-permissions-in-opencode)
  - [Stop the server and release the allocation](#8-stop-the-server-and-release-the-allocation)
- Other models
  - [Muse Glimmer BF16](#9-run-meta-muse-glimmer-in-bf16)
  - [Gemma 4 31B BF16](#10-run-gemma-4-31b-in-bf16)
  - [Muse Glimmer GGUF](#11-run-quantized-meta-muse-glimmer)
  - [Gemma 4 QAT](#12-run-quantized-google-gemma-4-31b-it)
- [Adaptive GPU setup and optional Slurm settings](#13-adapt-to-available-gpu-memory)
- [Connect another model](#14-connect-a-model-that-is-not-listed)
- [Use Codex instead of OpenCode](#15-choose-codex-instead-of-opencode)
- [GPU memory, storage, and model benchmarks](#reference-gpus-memory-and-model-selection)
  - [Storage and existing installations](#storage)
  - [Published benchmarks and local pilots](#model-families-and-benchmarks)
- [Benchmark harness](benchmarks/README.md)

## 1. Log in and open the tutorial

On your cluster’s login node:

```bash
git clone https://github.com/rornelas2/OpenSource_Agentic_Model_Setup.git
cd OpenSource_Agentic_Model_Setup
export TUTORIAL_DIR="$PWD"
```

The next step submits a compute job with **no GPU request**. Use a partition
your account can access. Setup and serving can use the same partition if it
accepts both job types. Add `--account` if your site requires it.

### UC Merced Pinnacles example

On **Pinnacles at UC Merced**, use `short` for setup and `gpu` or
`cenvalarc.gpu` for inference. A live allocation check required an explicit
partition and confirmed Python 3.11.5 on `short`. Other clusters should use
their own partition names. [UC Merced cluster documentation](https://ucm-it.github.io/hpc_docs/docs/hpcdocs/HPC-clusters/campus-clusters/)

```bash
sinfo -o '%P %G %f'
```

Read the `GRES` column for advertised GPUs and `AVAIL_FEATURES` for details
like VRAM. On Pinnacles, `gpu` lists A100 40 GB nodes and `cenvalarc.gpu`
lists L40S and H200 nodes. The `test` and `dept.appliedmath` partitions also
show GPU nodes despite their names. The latter includes A100 80 GB nodes
and requires an eligible account. `(null)` in `GRES` means that row has no GPU
resources. [UC Merced Slurm tutorial](https://ucm-it.github.io/hpc_docs/docs/hpcdocs/hpc-tutorials/intermediate_hpc/)

## 2. Install Inkling 2 Mini and OpenCode

Use Python 3.11, internet access, and shared storage for the roughly 20 GB
checkpoint, the vLLM environment, and package caches. The default storage root
is `$HOME/local-agent`. Set `LOCAL_AGENT_ROOT` or `LOCAL_AGENT_SCRATCH` to
override it. See [storage](#storage).

From the checkout on the login node:

```bash
SETUP_SLURM=(--partition=short)  # Pinnacles. Use your site's setup partition.
# Use SETUP_SLURM=() if your site's default partition accepts setup jobs.

srun "${SETUP_SLURM[@]}" --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=32G --time=01:00:00 \
  bash -c 'bash scripts/setup-inkling.sh && bash scripts/download-inkling.sh && bash scripts/setup-opencode.sh'
```

The last script installs the pinned Linux x86-64 OpenCode client. Omit it
if you already have OpenCode. The Inkling runtime uses CUDA 13.2 and needs a
compatible NVIDIA driver. [vLLM serving recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini)

## 3. Start the model server

```bash
bash scripts/serve-local-agent.sh
```

To use Pinnacles’ general GPU partitions:

```bash
bash scripts/serve-local-agent.sh --partition=gpu,cenvalarc.gpu
```

From a login node, the launcher tries one detected 80 GB or larger GPU,
then two matching GPUs on one node, then one compatible GPU. Inside an
existing GPU job, it checks the assigned devices. It prints the context
and OpenCode config. First startup may take several minutes. See
[adaptive settings](#13-adapt-to-available-gpu-memory).

**Recorded validation:** One A100 80 GB served a 262,144-token window, returned a
structured tool call, and generated after a synthetic 260,017-token prompt in
70.7 seconds. The dual-card 262K layout, physical 32 GB cards, and full Inkling
coding sessions are still unverified.

## 4. Open a shell on the serving node

Keep the server running. From a second login terminal, enter its allocation
using the job ID printed at startup. Follow your site's instructions if it
handles overlapping steps differently.

```bash
srun --jobid=JOB_ID --overlap --nodes=1 --ntasks=1 --pty bash
```

Once the compute shell opens:

```bash
cd ~/OpenSource_Agentic_Model_Setup
export TUTORIAL_DIR="$PWD"
export LOCAL_AGENT_ROOT="${LOCAL_AGENT_ROOT:-$HOME/local-agent}"
export PATH="$LOCAL_AGENT_ROOT/tools/opencode-v1.18.30:$PATH"
```

Use the same storage paths as in the server shell. If you already have an
interactive GPU shell, you can start the server there in the background:

```bash
bash scripts/serve-local-agent.sh > inkling-server.log 2>&1 &
export MODEL_SERVER_PID=$!
```

## 5. Send a request to the model

From the serving node:

```bash
curl --fail http://127.0.0.1:8000/v1/models
curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 17 * 23? Reply with only the number."}],"chat_template_kwargs":{"reasoning_effort":"none"},"max_tokens":32}'
```

The model list reports `inkling-2-mini` and the running context limit. Look
for `391` in `choices[0].message.content`.

## 6. Run the OpenCode coding exercise

In the serving node’s shell, select the config printed at startup. Set
`PROFILE=inkling` if the server selected 32K.

```bash
PROFILE=inkling-262k
mkdir -p "$LOCAL_AGENT_ROOT/work"
cp -R "$TUTORIAL_DIR/examples/repair-mean" "$LOCAL_AGENT_ROOT/work/first-agent"
cd "$LOCAL_AGENT_ROOT/work/first-agent"
cp "$TUTORIAL_DIR/config/opencode-$PROFILE.json" opencode.json
python3 -m unittest -v
opencode
```

Use a fresh exercise directory on repeat visits. The tests initially fail.
Ask OpenCode to fix `mean_readings` so it ignores `None`, includes zero, and
raises `ValueError` when no readings remain. Ask it to leave
`test_summary.py` intact and run the tests. Approve the proposed changes, then
exit OpenCode and verify the result:

```bash
python3 -m unittest -v
cmp "$TUTORIAL_DIR/examples/repair-mean/test_summary.py" test_summary.py
```

All four tests should pass. A silent `cmp` confirms the test file is unchanged.

## 7. Use the agent in your own project

Run the client from your project directory on the serving node. Copy the
matching `config/opencode-*.json` to `opencode.json`, or merge its provider
into an existing config. The project can live outside this checkout.

### Changing thinking levels in either harness

| Model | Levels | Default |
|---|---|---|
| Inkling | `none`, `minimal`, `low`, `medium`, `high`, `xhigh` | `high` |
| Muse | `low`, `medium`, `high`, `xhigh` | `high` |
| Gemma | `none`, `high` | `none` |

In OpenCode, use **Ctrl+T** or `opencode run --variant low ...` for a supported
variant. In Codex, use `/model` or pass `--thinking` before the profile name.

### Asking for fewer permissions in OpenCode

The supplied configs prompt for edits and shell commands. To allow routine
actions while keeping prompts for `sudo` and common recursive `rm` forms, merge
this `permission` object into your project config:

```json
"permission": {
  "*": "allow",
  "bash": {
    "*": "allow",
    "*sudo*": "ask",
    "*rm *-r*": "ask",
    "*rm *-R*": "ask",
    "*rm *-fr*": "ask",
    "*rm *--recursive*": "ask"
  }
}
```

OpenCode applies the last matching rule. These patterns govern approval prompts.
[OpenCode permissions](https://opencode.ai/docs/permissions/)

### Using your project's own environment

Activate your project environment before starting the client. Its file and
shell tools run in the project environment while the server keeps its own
environment. Put exact interpreter and test commands in your project's
`AGENTS.md`. [Environment guide](env/README.md)

## 8. Stop the server and release the allocation

Exit OpenCode with `/exit` or Codex with `/quit`. For the foreground launcher,
press Ctrl-C in the **server terminal** to stop serving and release its Slurm
job. Exit the client shell too. For a background server inside your own
interactive allocation, stop its saved PID before exiting the allocation:

```bash
kill "$MODEL_SERVER_PID"
wait "$MODEL_SERVER_PID"
exit
```

If the connection drops, use `squeue --me` and cancel the specific server job
with `scancel JOB_ID`. The environment and downloaded weights can be reused
for another session by starting at [step 3](#3-start-the-model-server).

## 9. Run Meta Muse Glimmer in BF16

Use one 80 GB or larger GPU. See [requesting a GPU shell](#optional-slurm-settings).
The server defaults to 32K on an 80 GB A100 and 128K on an H200-class card.
The H200 OpenCode exercise and an A100 80 GB pilot were recorded separately.

```bash
srun "${SETUP_SLURM[@]}" --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=64G --time=01:00:00 \
  bash -c 'bash scripts/setup-muse.sh && bash scripts/download-muse.sh'
```

On the allocated compute node, run `bash scripts/serve-muse.sh`. The alias is
`muse-glimmer-30b`. Use the printed config, `opencode-muse-a100.json` at 32K
or `opencode-muse.json` at 128K.

## 10. Run Gemma 4 31B in BF16

Use one 80 GB or larger GPU. The server defaults to 32K on an 80 GB A100 and
98,304 tokens on an H200-class card. Short chat, streaming, and an OpenCode
repair were verified on H200, and an A100 80 GB pilot was recorded at 32K.

```bash
srun "${SETUP_SLURM[@]}" --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --time=01:00:00 \
  bash -c 'bash scripts/setup-gemma.sh && bash scripts/download-gemma.sh'
```

On the allocated compute node, run `bash scripts/serve-gemma.sh`. The alias
is `gemma4-31b`. Use the printed config, `opencode-gemma-a100.json` at 32K
or `opencode-gemma.json` at 96K. Both BF16 checkpoints use about 60–63 GB
of disk space before runtime files and caches.

## 11. Run quantized Meta Muse Glimmer

Muse GGUF uses the official Dynamic Q4 checkpoint, about 19.7 GB on disk.
Prepare CUDA 13, a C++ compiler, and CMake for the llama.cpp build.

```bash
srun "${SETUP_SLURM[@]}" --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=01:00:00 \
  bash -c 'bash scripts/setup-muse-gguf.sh && bash scripts/download-muse-gguf.sh'

bash scripts/serve-local-agent.sh muse
```

Use `opencode-muse-gguf.json` at 32K or `opencode-muse-gguf-128k.json`
at 128K. A 40 GB A100 validated 32K chat, tools, and the coding trials.
The dual-40 GB path started at 128K and passed short chat checks.

## 12. Run quantized Google Gemma 4 31B IT

Gemma QAT uses Google's INT4 W4A16 checkpoint, about 23.3 GB on disk.

```bash
srun "${SETUP_SLURM[@]}" --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=01:00:00 \
  bash -c 'bash scripts/setup-gemma-qat.sh && bash scripts/download-gemma-qat.sh'

bash scripts/serve-local-agent.sh gemma
```

Use `opencode-gemma-qat.json` at 32K or `opencode-gemma-qat-128k.json`
at 128K. A 40 GB A100 validated chat, streaming, tool calls, and subagent
delegation. The dual-40 GB path started at 128K and passed short chat checks.

For any alternative, use the config printed at startup. Run the same
[API check](#5-send-a-request-to-the-model) and [repair exercise](#6-run-the-opencode-coding-exercise)
with that model's alias and config.

## 13. Adapt to available GPU memory

```bash
bash scripts/serve-local-agent.sh         # Inkling 2 Mini
bash scripts/serve-local-agent.sh muse    # Muse GGUF
bash scripts/serve-local-agent.sh gemma   # Gemma QAT
```

On two matching cards, Inkling and Gemma use tensor parallelism and Muse GGUF
uses layer splitting. The cards must be on the same node. The client config
reserves 8,192 output tokens within the advertised context. Single-card 128K
inference for Muse GGUF and Gemma QAT remains unverified.

### Optional Slurm settings

Run `sinfo -o '%P %G %f'` for your site’s inventory. Pass `--partition=NAME`
or `--account=PROJECT` when required. Set `LOCAL_AGENT_GPU_TYPE` if generic GPU
requests are disallowed. To target a known large-card pool with custom labels,
set `LOCAL_AGENT_LARGE_GPU_TYPE` and optionally
`LOCAL_AGENT_LARGE_GPU_PARTITION` or `LOCAL_AGENT_LARGE_GPU_CONSTRAINT`.
[Slurm GPU resources](https://slurm.schedmd.com/gres.html)

To get a GPU shell directly, replace `GPU_PARTITION` with a partition name
and add any type or constraint needed for the requested VRAM:

```bash
srun --partition=GPU_PARTITION --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=8 --mem=128G --time=01:00:00 --pty bash
```

## 14. Connect a model that is not listed

Choose an instruction-tuned checkpoint with documented tool calling. Check
the runtime’s support for its architecture and quantization, budget VRAM for
weights and context, and pin the model revision and runtime version.
[vLLM supported models](https://docs.vllm.ai/en/stable/models/supported_models/) ·
[vLLM tool calling](https://docs.vllm.ai/en/stable/features/tool_calling/)

Serve it on the allocated node at `127.0.0.1`. Use the model’s own chat template
and parsers. Check `/v1/models`, a short chat request, and a tool call with a
follow-up tool result. Copy an existing OpenCode config as a template. Match
the server alias, loopback URL, and context and output limits, then run the
[repair exercise](#6-run-the-opencode-coding-exercise).

## 15. Choose Codex instead of OpenCode

### Install Codex once

```bash
srun "${SETUP_SLURM[@]}" --nodes=1 --ntasks=1 --cpus-per-task=2 \
  --mem=4G --time=00:10:00 bash scripts/setup-codex.sh
```

From your project directory on the serving node:

```bash
python3 "$TUTORIAL_DIR/scripts/launch-codex.py" inkling-262k
```

Use the profile printed by the server. Use `--list` to see profiles and
`--check` before the profile name to verify the endpoint and model picker.
The launcher uses the local Responses API and stores sessions under
`$LOCAL_AGENT_ROOT/codex/PROFILE`. Use `/status` to check the active model.
For a custom port, pass `--base-url http://127.0.0.1:8001/v1` before the profile.

Codex CLI 0.154.0 completed a short repair with Muse GGUF at 128K and a
file-read tool round trip at 32K. A full Inkling Codex session remains
unverified.

## Reference: GPUs, memory, and model selection

Slurm's `--mem` requests **system RAM**. GPU VRAM holds model weights, the KV
cache, and inference buffers. The launcher checks total and free VRAM on
devices visible to the job. A context quoted as 262K is the combined input
and output window.

### Storage

The default persistent root is `$HOME/local-agent`. Use `LOCAL_AGENT_ROOT`
for model weights and environments on a shared filesystem, and
`LOCAL_AGENT_SCRATCH` for build and runtime caches. Check your quota before
downloading several checkpoints.

To reuse an older installation, point these variables at the existing paths
so absolute virtual-environment paths still work. Copy any existing revision,
completion, commit, and build-profile markers alongside the originals using
the new names `.local-agent-revision`, `.local-agent-complete.json`,
`.local-agent-commit`, and `.local-agent-build-profile`. Refresh your
project config to select the `local-agent` provider.

### Model families and benchmarks

Publisher scores motivate the default model choice. They use different
harnesses and are separate from the repository's measurements.

| Model | SWE-bench Verified | Terminal-Bench 2.1 |
|---|---:|---:|
| Inkling 2 Mini | 79.2% | 71.6% |
| Muse Glimmer 30B | 76.0% | 51.7% |
| Gemma 4 31B | 66.6% | 43.4% |

[Inkling evaluations](https://huggingface.co/thinkingmachines/Inkling-2-Mini#5-evaluations) ·
[Muse and Gemma comparison](https://huggingface.co/meta-models/Muse-Glimmer-30B#benchmarks)

The [benchmark report](benchmarks/results/aggregate/report.md) contains local
Gemma and Muse pilot results, including sample sizes, pass rates, and latency.
The [benchmark guide](benchmarks/README.md) explains the suites and how to
reproduce them.
