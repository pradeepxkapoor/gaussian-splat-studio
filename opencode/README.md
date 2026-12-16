# One job through a small local model

Studio can run on its own. This optional integration is for someone who wants [OpenCode](https://opencode.ai/docs/cli/commands/) to start the job and report a checked result. The agent makes one call with no arguments. Studio reads the original directions, recognizes parts, builds the scene and checks the output locally.

## Start with one file

After setup, the [one-file launcher](loop.py) accepts the original image and directions. Pick one line. The first runs Studio directly. The others start the verified OpenCode launcher with an offline model.

```sh
python -B opencode/loop.py "image.png" "Gently sway the tree. Keep the camera still."
python -B opencode/loop.py "image.png" --request-file "request.txt" --model small
python -B opencode/loop.py "image.png" --model medium
```

Omit the text for automatic motion. Each new job gets its own folder in the current directory. Set `--out` to a new directory to name it. The image and original UTF-8 text are copied locally. Use `--prepare-only` to create a job without starting a model or rendering. To reuse a job pass its folder in place of the image, without new directions. All result paths under the current directory are relative to that directory. If a choice is uncertain, open `review_page` in the local browser. Click a subject to inspect its outline. Pick just the missing motions. Copy the answers or use the checked command from the original terminal directory. The page is created locally after a model session closes. It contains the image and request, so keep it private. A missing subject can stay on hold. If the page is unavailable, use the [numbered sheet](../gaussian-splat-studio/references/workflow.md#answer-a-review).

## Use an existing OpenCode agent

Add the [prepared job tool](../gaussian-splat-studio/references/tool.md) to your own client for a specific job, or install the [skill](../gaussian-splat-studio/SKILL.md) and let the agent run the standard CLI. In a project OpenCode can discover the folder `.opencode/skills/gaussian-splat-studio/`. Keep the entire skill folder together. [OpenCode skill discovery](https://opencode.ai/docs/skills/)

For a project-local [OpenCode command](https://opencode.ai/docs/commands/), copy [studio-loop.md](studio-loop.md) to `.opencode/commands/studio-loop.md` in this source checkout. Use `/studio-loop jobs/first` after completing setup. It asks the current agent to use the normal terminal with the active Python environment. It has no automatic shell expansion or model override. The active chat model receives the path and any text you type. Use a prepared folder to keep request text local, or run the CLI directly for sensitive paths. The result is only as reliable as the terminal tool available to that agent.

For a prepared tool, tell the agent “Run the prepared Studio job. Call studio_run now with {}.” If a result says `review`, check the numbered sheet. The [review procedure](../gaussian-splat-studio/references/workflow.md#answer-a-review) keeps the other decisions.

## Repeat the local Qwen test

The following commands run from the repository root. They use the Python environment from the [installation guide](../README.md) and an existing OpenCode v2 CLI. Tested on Windows x64 with the CLI bundled with desktop version 2.5.1. Set `OPENCODE_EXE` to its absolute path if necessary.

1. For named motion requests, set up [local vision](../gaussian-splat-studio/references/workflow.md#setup) first. Keep the working directory or `GS_WORKDIR` consistent between installation and execution.
2. In PowerShell run `& ./opencode/prepare-local.ps1` once for the optional Windows x64 CPU build of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13331) and the Q4_K_M weights for [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) and [1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF). The script downloads pinned files over HTTPS and checks their SHA-256 hashes. Check the upstream licenses before distributing weights. Default location is `opencode/local`. Set `STUDIO_LOCAL_MODELS` to choose another folder. If using your own compatible build, set `LLAMA_SERVER` to its absolute executable path and provide the same `small.gguf` and `medium.gguf`.
3. Put a single still and optional UTF-8 `request.txt` in `jobs/first`. For example, “Make a 4-second loop at 24 fps. Gently swing the arm and pulse the right light. Lock the camera.” Supply `studio.json` for exact file names or settings. [Job format](../gaussian-splat-studio/references/workflow.md#prepared-folders-and-small-agents)
4. Check settings and then start a real job with one of the two model sizes.

```sh
python -B opencode/local_job.py small jobs/first --dry-run
python -B opencode/local_job.py small jobs/first
python -B opencode/local_job.py medium jobs/first
```

The launcher uses the [two-step agent setting](https://opencode.ai/docs/agents/) and a [64-token model output limit](https://opencode.ai/docs/models/) to keep the model's reply short after the call. It reads structured tool output separately from model text.

Each invocation starts a CPU-only inference server on loopback with a fresh key, creates temporary OpenCode state, and supplies a [job-specific tool](../gaussian-splat-studio/adapters/prepared.py) over standard input and output. The [permissions](https://opencode.ai/docs/permissions/) expose only `studio_run` to this agent. The local program supplies the tool instruction. The language model sees the short command and tool receipt. The image, movement text and file selection stay with Studio. No hosted model account or paid fallback is used. OpenCode itself can perform its own startup checks.

On success the launcher verifies file locations, compares the movie hash with the decoder receipt, prints JSON, and shuts the model down. A missing tool event, a changed source or mismatched movie is a failure even if the model said “done”. A dry run only validates job settings. It skips image decoding, inference and rendering. A review or error requires inspection. Run `python gaussian-splat-studio/scripts/studio.py run jobs/first` directly to see the full local diagnostics. Avoid concurrent writers to the same project directory.
