# Substrate agent harness architecture

**Proposed V2 design · 13 December 2026**
[Delivery plan](V2.md) · [Current inference tests](README.md) · [Hermes Desktop](https://hermesagent.com/docs/user-guide/desktop)

Open a project in Hermes Desktop, ask for a change, review the proposed commands and diff, then inspect the tests and what the task cost. If the GPU disappears, the project, approved changes and record of completed work should survive.

The desktop replaces the original framebuffer as the working interface. Hermes owns the conversation and tool loop. Substrate supplies the model connection, workspace policy, checkpoints and measurements. The original engine stays available for independent experiments.

## Deployment

```mermaid
flowchart TD
    UI["Hermes Desktop on Windows"] -->|Authenticated session| H["Hermes gateway and agent"]
    H -->|Model requests| API["Substrate inference adapter"]
    API -->|One active engine| GPU["Inkling 2 Mini on GPU"]
    H -->|Proposed action| P["Tool policy and approvals"]
    P -->|Approved action| W["Isolated Linux workspace"]
    H <-->|Load and checkpoint| M["Project state and memory"]
    W -->|Diff and test artifacts| M
    H -->|Task events| T["Read-only metrics collector"]
    API -->|Request timings| T
    GPU -->|Device samples| T
    T --> D["Performance dashboard"]
    UI -.->|Open current run| D
```

| Deployment | Where Hermes runs | Where Mini runs | What persists |
|---|---|---|---|
| **2A · Colab proof** | In the notebook runtime, with a notebook prompt cell | Same runtime, L4, loopback API | Only explicitly exported checkpoints and saved artifacts |
| **2B · Desktop workstation** | A dedicated account on a persistent Linux host, accessed from Windows | A replaceable GPU worker on a supported private network | Repository, project records, approved memory and run history on the Linux side |

Start with 2A. Do not assume Windows or a remote gateway can reach Colab localhost. For 2B, use a GPU endpoint reachable from the gateway through an authenticated private connection. Keep Colab as an independent notebook deployment unless a supported connection is verified. The workstation can use a private GPU VM without changing Desktop. See [Colab runtime restrictions](https://research.google.com/colaboratory/faq.html).

## Six components

### 1. Desktop UI

Use the native Hermes Desktop client and its authenticated remote gateway connection. Reuse chat, sessions and terminal features. Start with a companion dashboard linked by run ID. Custom approval cards, status indicators and dashboard links are proposed integrations. Validate supported extension points before changing Desktop.

| Surface | User interaction |
|---|---|
| Project and session | Choose a repository, branch and checkpoint. Show the effective workspace path and whether it is temporary. |
| Conversation | Stream short responses and visible tool activity. Offer stop, retry and resume. Show a concise task summary after reconnection. |
| Review | Show the exact command, target, proposed diff, permission requested and result. Approve once or reject. |
| Status | Show model, selected engine, GPU placement, context remaining and last successful checkpoint. Make stock fallback visible. |
| Performance | Open the current run in the dashboard. Show when the most recent sample arrived. |

The human host terminal and the agent execution environment may be different machines. Label both. A Desktop session is privileged, so use a dedicated account and keep the gateway private. Desktop never needs direct access to the GPU API or Docker socket.

### 2. Agent runtime

Use one pinned Hermes profile per project and one active generation per worker initially. Hermes prepares context, requests a response, validates structured tool calls, executes permitted actions and feeds bounded results back to Mini. Substrate assigns stable session, run, request and tool-call IDs. Record actions and results without private reasoning.

| State | Transition |
|---|---|
| Ready | Establish workspace identity, permissions and model readiness before accepting a task. |
| Running | Generate a reply or request a tool. Stop at the configured turn, elapsed-time or token limit. |
| Awaiting approval | Pause the proposed action. Bind consent to its arguments, repository revision and diff. Invalidate consent if any change. |
| Paused | Preserve progress after a disconnect, budget limit or ambiguous tool outcome. Require reconciliation before retrying a write. |
| Complete or cancelled | Save the diff, tests, outstanding issues and timings. Release the generation slot. Stop owned processes on explicit shutdown. |

The initial 4,096-token context includes system instructions, tool schemas, history, tool output and the reply. Reserve 1,024 tokens for generation. Measure the rendered prompt with the model tokenizer. Expose only the tools needed for the task, summarize older turns and keep large artifacts outside the prompt. If the remaining prompt cannot fit, pause and explain what needs narrowing.

### 3. Inference API

Keep [run.py](run.py) as a short-lived parity probe. Add a separate supervisor for interactive use. After verification, start exactly one server, wait for readiness, reuse its PID across turns and stop it on shutdown. A listener on an occupied port is not proof of ownership.

| Contract | Purpose |
|---|---|
| `GET /health` | Confirm llama.cpp readiness before opening a session. |
| `GET /v1/models` | Discover the actual served model ID and check it against the deployment manifest. |
| `POST /v1/chat/completions` | Send messages and tool schemas. Assemble streamed fragments before parsing an action. |
| `POST /v1/chat/completions/input_tokens` | Count the full chat request including tools before generation. This endpoint is specific to llama.cpp. |
| `GET /metrics` | Collect server counters privately when enabled. Keep this separate from the model endpoint exposed to the harness. |

For 2A, the OpenAI-compatible base URL is `http://127.0.0.1:18086/v1`. For 2B, authenticate the gateway to the private worker and terminate the connection at a restricted service boundary. Never expose the unauthenticated inference port publicly.

Select the hybrid candidate only after layout, isolated kernel, greedy ID and dispatch checks. Show stock mode explicitly if verification fails. Test one full tool round trip with the actual GGUF template before enabling agent actions. On invalid tool JSON, stop the action and report the error. On GPU loss, pause the run. Switching engine or provider requires explicit selection. Keep hosted fallbacks disabled, including auxiliary model calls.

### 4. Linux workspace and tools

Use a disposable fixture in Colab. A working directory alone cannot contain arbitrary shell access. Begin with fixed tools and no general shell. For Desktop use a [Hermes Docker backend](https://hermesagent.com/docs/user-guide/configuration) with a per-session container, or a dedicated Linux VM over SSH for full OS access. Enforce policy at the executor, including built-in tools.

| Access | Initial policy |
|---|---|
| List, search, read and Git diff | Allow within the assigned project after resolving paths and symlinks. |
| Edit and test | Permit scoped patches and a fixed test command in a disposable fixture. Review writes in a real project. Run repository code in isolation with time and output limits. |
| Shell, browser, network and MCP | Disabled initially. Add named operations and destinations individually. Begin with read-only MCP. |
| Push, publish, delete, send or spend | Require explicit approval for the precise action and destination. |
| Credentials and host resources | Keep secrets out of model context. Never mount the Docker socket or the entire user home into the agent workspace. |

Treat files, web pages and tool results as untrusted input. Store the tool-call ID and intended action before execution. Record exit status, output digest and resulting Git state afterward. If a connection breaks in between, inspect the result before any retry.

### 5. Memory and recovery

| Scope | Store | Lifetime |
|---|---|---|
| Active context | Current prompt, bounded tool output and GPU KV cache | Recreated after worker loss |
| Hermes profile | Approved preferences and conventions in [Hermes memory](https://hermesagent.com/docs/user-guide/features/memory) | Scoped to user and project |
| Project checkpoint | Goal, short summary, pending actions, Git base, approved patch, new files, tests, revisions and tool ledger | Explicit export in 2A, persistent project storage in 2B |
| Artifacts | Diffs, test reports and sanitized metrics referenced by digest | Project retention policy |

Save an atomic checkpoint after each completed mutation and before intended shutdown. In 2A, clearly distinguish a runtime-local save from a successful external export. Offer an opt-in Drive location for approved content. Exclude credentials, raw chats, private reasoning, model weights and live process state. Treat patches as sensitive. Never restore approvals as permissions.

On resume, verify artifact hashes and repository base, show differences, reconcile unfinished actions and revalidate the model. A changed base requires review before applying the patch. A fresh GPU reconstructs context from saved project state. Unsaved runtime-local changes may be lost on eviction.

### 6. Performance dashboard

Build a read-only companion view first. Join run events with server counters and GPU samples by worker ID, run ID and timestamp. Keep prompts and file contents out of the metrics stream. Retain the last good sample with its age when a worker disappears.

| Panel | Data and interpretation |
|---|---|
| Worker | GPU model, utilization, VRAM used/total, placement, server uptime and heartbeat. Use device samples plus server logs. Distinguish compiling, loading, idle and decoding. |
| Inference | Time to first generated token, prompt tokens/s, decode tokens/s, rendered context and errors. Measure from the adapter and [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9/tools/server/README.md). Separate queue time and model loading. |
| Agent | Task wall time, tool duration, approval wait, retries, context reductions, test results and completion rate. Count success only when acceptance criteria pass. |
| Cost | Report actual provider units if available. Otherwise label estimates with the assumed rate or display unavailable. Include startup and failed attempts in cost per successful task. |
| Comparison | Record GPU, driver, build and GGUF revisions, engine, offload and workload. Keep benchmark medians separate from interactive task measurements. |

No reliable expert-routing trace exists in the current integration. Add that panel only after instrumenting and measuring its overhead. A dispatch log confirms a selected path, not a speedup.

## Acceptance scenario

1. Boot a clean L4 runtime, verify the selected engine and complete two turns with one server PID.
2. Ask Hermes to repair a failing duplicate-preservation test in a disposable repository. Verify the tool-call ID, approved patch, visible tests and hidden ordering test.
3. Reject an out-of-scope write and a malformed tool request. Confirm no filesystem change.
4. Disconnect the worker immediately after a patch. Resume from a durable checkpoint on a fresh worker. Confirm the patch appears exactly once and no permissions carry over.
5. Compare matched stock and candidate runs. Show task success, GPU placement, latency, tool time and cost availability. A missing metric stays unavailable.
6. Repeat through Hermes Desktop on the private deployment. Close the client, reconnect, inspect the saved diff and stop the worker. Verify the server exits and the project remains accessible.

For implementation, follow the [six proposed PRs](V2.md#implementation-sequence). Keep the inference notebook intact until L4 confirmation. The desktop integration follows the notebook tool round trip and recovery test.
