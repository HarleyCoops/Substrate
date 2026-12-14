# Hermes on Colab · V2A

[Open Agent.ipynb for a fresh GPU runtime](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/main/00-engine/inkling2/v2/Agent.ipynb)

## Have a conversation in the notebook

Start the station once. Use the new chat cells or run this in an existing notebook where the checkout lives at /content/substrate-agent.

```python
%run -i /content/substrate-agent/00-engine/inkling2/v2/chat.py
```

Reuse the same chat object across cells. Each call resumes the previous native Hermes session against the current local model. No need to paste tasks into a separate terminal.

```python
print(chat.send("Remember the project codename Larch."))
print(chat.send("Use read_file to inspect risk.py in my workspace."))
print(chat.send("What was the codename and what did the file contain?"))
```

The example assumes risk.py exists in `chat.workspace`. For a self-contained test run `verify_chat(station)`. It checks three replies, an actual read of a fresh random file and recall of two independent values after the file is gone. It runs separately from your conversation.

- Use `chat.last["tools"]` to inspect tool names, completion status and durations.
- Use `chat.session` to identify the current Hermes conversation. Save the ID if you want to reopen it later with `Chat(station, session=your_id)` in the same VM.
- Use `chat = chat.new()` to start another conversation. Files in the workspace remain shared.
- Notebook chat enables Hermes's file toolset including search, read, write and patch. Its working directory is not a sandbox. Use a disposable VM, trusted prompts and no mounted secrets.
- Before sending, chat restarts an exited model from the cached files. A failure during generation is reported without automatically replaying a tool or prompt. Review the workspace before retrying. The per-turn timeout defaults to 900 seconds.

## Native Hermes CLI

Run the following in the notebook that owns the running V2 station. It writes a launcher for the current model ID, port and PID.

```python
from ink import install_cli
ink = install_cli(station)
```

Run `/content/substrate-v2/ink` in the Colab terminal. The launcher verifies the live model and context, then opens the classic Hermes CLI on the station's local OpenAI-compatible endpoint. Use `/exit` to leave the chat. Rerun the launcher cell if the model server restarts. No desktop dependencies are required.

The CLI has its own profile and starts in `/content/substrate-v2/workspace`. It uses normal Hermes tools and approval prompts with the terminal user's permissions. The workspace is not a sandbox. It sets a 32-turn limit. The notebook's custom tool allowlist, budget monitor and timeout apply only to `station.task()`. Keep the notebook connected and run one request at a time on the shared server.

### Watch a complete repair

Run `from drawdown import prepare_demo, verify_demo` and `risk_demo=prepare_demo(station)` in the notebook. Paste the printed task into the Hermes terminal. Review the change to risk.py, then run `verify_demo(risk_demo)` in the notebook to check the original cases plus two additional cases. This executes the edited Python in your runtime. Keep the VM free of secrets and review the code first.

## Ask about a public GitHub repo

With a running 65,536-token V2 station in the original V1 notebook, run this cell to pick up the new task client without restarting the server.

```python
import subprocess
subprocess.run(["git","-C","/content/substrate-agent","pull","--ff-only","origin","main"],check=True)
%run -i /content/substrate-agent/00-engine/inkling2/v2/upgrade.py
```

```python
answer = station.task("Trace the Astra reasoning pipeline. Read the README, docs/ASTRA_PIPELINE.md and relevant source. Cite lines and distinguish independent retries from feedback.",
                      repo="HarleyCoops/Math-To-Manim", max_tokens=4096)
```

The model can list paths and read numbered lines. Math-To-Manim in a question selects that repo automatically. Use an explicit owner/repo for others. Each task snapshots the public default branch once using Git and retrieves text via curl from raw.githubusercontent.com. No credentials, checkout, writes to GitHub or repository execution. Git and curl are fixed subprocesses outside the Python socket guard. Only repo names and requested paths go to GitHub. Each read verifies the Git blob ID and limits text to 512 KiB per file, 120 lines per call and 800 characters per line. Treat repository text as untrusted. The trace records commit, path and range. A successful read proves access, not accuracy. Empty or list-only repository traces fail. The per-request output allowance defaults to 4096, configurable to 8192. Input and reserved output must fit the actual context.

## Upgrade an existing 4,096-token V2 server

In the Colab terminal run `git -C /content/substrate-agent pull --ff-only origin main`. Then run this in the original notebook with its existing station variable.

```python
%run -i /content/substrate-agent/00-engine/inkling2/v2/resume.py
```

Only the owned model process is restarted. This reuses the installed Hermes environment, selected binary and downloaded model. V2 requests one 65,536-token slot and checks the effective window in /props against Hermes's 64,000 minimum. Each request reserves up to 4,096 output tokens by default. V1 stays at 4,096. Larger caches can affect GPU placement. Inspect the printed offload and context before comparing performance.

## Upgrade a running V1 notebook

After V1 selects an engine, run this once in a new cell in **that same notebook**. It reads the verified engine and model variables and the binaries in the current working directory. It leaves the benchmark and existing V1 logs alone.

```python
!git clone --depth 1 -b main https://github.com/HarleyCoops/Substrate.git /content/substrate-agent
%run -i /content/substrate-agent/00-engine/inkling2/v2/start.py
```

For subsequent actions use separate cells.

```python
station.status()
answer = station.task("Explain the difference between KV memory and agent memory.")
```

```python
station.stop()
```

If the initial task failed after startup, the station is still available. Use `proof = station.task()` to retry in a new disposable directory. Use `station.stop()` before restarting verification or returning to V1 to avoid loading two models. If the checkout already exists, skip the clone. Disconnect the runtime to stop billing.

## Scope and evidence

The L4 runtime runs both processes. The notebook starts the selected llama.cpp executable on loopback. The Linux CPU runs [Hermes](https://github.com/NousResearch/hermes-agent/tree/08b86d163caedc53e3ac051a9b493c5ea152260b) in a separate Python 3.14 environment. GPU placement depends on the actual server offload line. A stable server PID across requests indicates weight reuse. A dispatch marker confirms the custom kernel path was selected during that server session. No speed claim follows from either observation.

Ordinary questions without a selected repository have no tools. Tasks have no cross-turn memory. The proof mode has a single workspace function for a fixed Python file with an explicitly supplied correction. Only two approved source strings can be tested. The agent must read, reproduce failure, patch and retest. This is a tool integration check. No arbitrary shell, external model fallback, Drive mount or automatic restoration. The network guard limits Python connections in the agent process and is not an OS sandbox.

Run `bash install.sh /tmp/substrate` then `/tmp/substrate/hermes/.venv/bin/python smoke.py` from this directory to exercise real Hermes against a scripted local endpoint and fetch live public Math-To-Manim documentation. The smoke test cannot verify Mini tool calling. For a live pass require the printed tool trace and passing result on a GPU. If template handling fails, keep the error and use question mode to test ordinary chat independently.

The notebook prints elapsed task time, tool outcomes and server identity. A status sample taken between generations can show zero GPU utilization. Per-task JSON, profile data and server logs stay under /content/substrate-v2. They can contain sensitive data. Only export reviewed results.

## Task budgets

`station.task(question, repo="owner/project", max_iterations=32, time_budget_seconds=900, max_tokens=4096)` shows defaults. Requests include continuations. Each task logs the rendered input count, output reservation, remaining context and time to `budget.jsonl`. The final request, a low time reserve, at most 10% context left after output reservation, or twice the request count in tool calls triggers a wrap-up without tools. Large tool results can be shortened and counted again. Timeout can interrupt a generation before it produces an answer.

## Optional Linux desktop probe

In an existing V2 notebook, run the upgrade cell above, then run this cell.

```python
%run -i /content/substrate-agent/00-engine/inkling2/v2/colab_desktop.py
```

This installs X11 utilities and builds Hermes Desktop under a dedicated Linux account in the current Colab VM. It launches a temporary virtual display, with no public tunnel. The existing Mini server drives a separate Hermes worker with only two permitted actions. Inspect the window and open Settings. Review both screenshots and `desktop_report["actions"]`. The check compares OCR text and looks for Settings. A loading screen, onboarding or blocked Chromium sandbox can prevent verification. Desktop closes after the check. The installation lasts until the VM is deleted. This does not configure Desktop's built-in chat provider.

The Ubuntu CI probe runs Hermes with scripted model responses against the Linux app. Only a successful live Colab run demonstrates Mini selecting them.

## Use Inkling as Desktop's chat provider

Run this in the notebook where the V2 station is already running. Finish any previous probe first. For a fresh Agent notebook, use the optional native chat cell instead.

```python
import subprocess
subprocess.run(["git","-C","/content/substrate-agent","pull","--ff-only","origin","main"],check=True)
%run -i /content/substrate-agent/00-engine/inkling2/v2/connect.py
```

The launcher reuses the desktop build or installs it on first use. It validates the model listing and context, then sets the custom chat completions provider in `/var/lib/substrateui/inkling-profile/config.yaml` to the station's current loopback URL. A local placeholder key satisfies the client. It sends a fresh numeric challenge through the Electron composer and checks the rendered response and new server timing lines. Leave the station idle during this check.

```python
desktop.send("Explain how a KV cache works in two sentences.")
```

The first image shows the window after submission. Run `desktop.screen()` to refresh while the model answers. Call `desktop.close()` to end the UI session and leave the model running. Reconnect after changing servers. The notebook sends text and displays screenshots over local pipes. There is no public remote desktop or browser URL.

Desktop uses its own Hermes agent with a 32-turn setting. The station worker's tool allowlist, per-request budget log and timeout do not apply to native chat. Use trusted input. The Linux user has access to its own profile, the network and files readable by that account. Screenshots and history may include private messages. Clear notebook outputs before sharing. The profile disappears when Colab deletes the VM.

## Overnight check for a running station

Keep the station idle during this check. Each cycle starts a new native Hermes CLI conversation, resumes its session ID and requests a real file read. Two fresh random strings test both recall and tool output. The CLI file toolset also allows edits. Use a disposable runtime without mounted storage or secrets. This does not exercise a continuously open interactive terminal.

```python
from soak import overnight
report = overnight(station, hours=6, interval=600)
```

The loop stops at the deadline, after two consecutive failures or when the server exits. It never starts a replacement GPU or reconnects a disconnected Colab VM. It leaves the station and runtime running. GPU billing can continue until disconnection. Logs in the session directory contain outcomes and timings. Hermes separately stores chat history in the CLI profile. Save the JSONL report before deleting the VM.

New station launches use a separate process session to isolate the model from signals sent to the notebook process group. This change does not explain a previous clean shutdown on its own.
