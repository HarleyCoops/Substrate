# Substrate

Run an open-weight model and a tool-using agent together on a single Colab GPU. Substrate keeps **Inkling 2 Mini** loaded across tasks. **Hermes Agent** decides when to call a tool and uses the result to plan its next step.

[Open the agent notebook in Colab](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/colab/hermes-v2/00-engine/inkling2/v2/Agent.ipynb) · [Setup and troubleshooting](00-engine/inkling2/v2/README.md) · [Original llm.asm project](UPSTREAM.md)

## Try it on an L4

1. Select a GPU runtime and run the setup cells. The first CUDA build is CPU intensive. GPU utilization can stay at zero during compilation.
2. Check the server PID, model name and effective context. V2 requests one 65,536-token slot. Hermes requires at least 64,000.
3. Run the fixture. Look for `read → test → patch → test` and `PASS 3/3`. The edit is restricted to one approved Python expression.
4. Ask a question in the same notebook. Check the file paths and line numbers in the tool trace against the returned commit.

```python
answer = station.task(
    "Read README.md and identify the inference components. Cite files and lines.",
    repo="HarleyCoops/Substrate",
    max_iterations=32,
    time_budget_seconds=900,
    max_tokens=4096,
)
print(answer["answer"])
```

Repository tools inspect the public default branch. Use a repo with the relevant files on that branch. A successful read verifies access. Check substantive claims against the cited code.

## What runs where

```mermaid
flowchart TD
    N[Colab notebook] --> H[Hermes task worker]
    H -->|Loopback chat API| S[Resident llama.cpp server]
    S --> G[Inkling 2 Mini on the GPU]
    H --> F[Controlled Python fixture]
    H --> R[Public GitHub file reads]
    H --> D[Optional Linux desktop test]
```

The task worker checks the rendered prompt before each model request. It tracks time, tool use and space for the answer. When a limit approaches it asks for a final response using the evidence collected so far. A hard timeout stops the worker. The model stays resident. Each new task starts with fresh conversation state.

## Evidence from one Colab run

| Observation | Result |
| --- | --- |
| GPU | NVIDIA L4, 23,034 MiB total |
| Memory after the fixture | 19,910 MiB in use |
| Five generation calls | 40.62–42.59 tokens/s |
| Fixture wall time | 12.81 seconds |
| Candidate dispatch | `MINI_DISPATCH situ 1152x8` |

These are observations from a short run. The optional V1 benchmark failed, so the speed difference against stock llama.cpp remains unmeasured. [V1 inference work](00-engine/inkling2/) covers the candidate and reference paths. [V2](00-engine/inkling2/v2/) adds the agent and its tools.

## Where the project came from

Substrate is a fork of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm). Its [original README](UPSTREAM.md) documents the upstream x86-64 assembly, GPU kernels and bare-metal experiments. The Colab path uses Linux, NVIDIA drivers, CUDA and llama.cpp with targeted custom kernel work. Upstream Qwen and RTX 3090 results belong to that separate implementation.
