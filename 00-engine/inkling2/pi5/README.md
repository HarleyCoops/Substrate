# Inkling on a 16 GB Raspberry Pi 5

This experiment asks whether earlier expert selections predict which parts of a disk-backed model to keep in the Linux page cache. A separate CPU-only build uses the [ARM64 routines](../snapdragon/mini_arm64.S) for graph scheduling and BPE merges. It runs llama.cpp matrix products on the CPU. No Adreno, Vulkan, TPU or cloud inference is required.

## Install in a private directory

Use 64-bit Linux and an SSD with space for the 10.32 GB IQ2_XXS file and build output. Keep the model outside the repository. Run from this directory. Set the model path to the file on your SSD.

```bash
umask 077
model="$HOME/substrate-pi5/Inkling-2-Mini-IQ2_XXS.gguf"
echo "bd4eb9ded7cabdafe9d94051fb75df947a75086f0575e09f69e61971e9029432  $model" | sha256sum -c -
bash build.sh "$HOME/substrate-pi5/bin"
server="$HOME/substrate-pi5/bin/inkling-pi5"
```

The source build needs Git, CMake, Python 3, a C/C++17 toolchain and access to the pinned llama.cpp checkout. It runs the assembly, observer and profile tests first. Alternatively extract the Linux ARM64 CI artifact to the same bin directory and run `chmod 700 "$server"`. The build targets Armv8.2-A with dot product instructions. The CI host tests Linux ARM64 compatibility. It cannot establish that the model fits on a Pi.

## First token and placement test

```bash
python3 experiment.py --server "$server" --model "$model" --learn --mib 128
```

Omit `--learn` to run the first completion only. The harness uses two CPU workers, one 2,048-token slot and a random loopback port with a per-launch API key. It stops each child before starting the next. It leaves logs and traces in a private session directory. It does not drop system caches, modify swap or install a service.

1. Generate four greedy tokens for a Canada prompt without the observer.
2. Collect router choices on a separate France prompt. Supply `--training-file path.txt` for a representative short input. This is observation only. There is no gradient update.
3. Repeat the Canada prompt with tracing but no hints.
4. Repeat it with tracing and Linux WILLNEED advice for up to 128 MiB of page-aligned expert regions. Compare the three Canada token sequences and the two Canada traces.

If those checks pass, try a later session with `--prior session-.../profile.json` and another training prompt. Half of the score comes from the earlier profile and half from the latest normalized selection counts. The default, without a prior, learns only from this session. A different model file name, length or modification time invalidates the prior. Only use trusted profiles for the same verified model.

## What the harness observes

[router.hpp](router.hpp) copies the eight selected IDs verbatim into a contiguous tensor after top-k selection. Only worker zero copies and logs. Each CSV row contains the cache slot, batch width, token offset within the batch and eight expert IDs in router order. The raw traces preserve visits. Slots 6, 24 and 36 all charge their selections to the same physical layer 6 when ranking storage. Trace files contain no prompt strings but can still reveal patterns. Keep session directories private.

[residency.py](residency.py) reads GGUF v3 metadata and validates the projection strides for the specified IQ2_XXS checkpoint. It ranks layer-expert pairs by selection frequency divided by compressed bytes, then admits whole gate/up and down ranges under a conservative page-rounded budget. Overlapping pages can be counted twice. The budget bounds advice, not total RAM consumption. Linux can ignore or evict advised pages.

The JSON report records token agreement, route agreement and the share of held-out expert selections in the planned set. It does not measure resident pages or prove that prefetch helped. The fixed order warms the OS cache. A follow-on test should randomize order over multiple unseen workloads, compare a static equal-byte plan and capture major faults, read bytes, first-token delay, tool completion and memory pressure. Compare to a full-day workload only after the small smoke test passes.

## Persistent Hermes conversations over Tailscale

This experimental path runs one authenticated Inkling server on the Pi and the Hermes agent on the client. SSH forwards a random client loopback port to Pi loopback port 18095. No tailnet-wide HTTP listener is required. The client exposes one bounded integer multiplication tool. Keep both hosts and the SSH account private. Anyone with the account can read the API key.

After the short experiment passes, stop other model servers and run these commands on the Pi from the source directory with the verified binary in `$server`. The model stays in `~/substrate-pi5`. This installs and enables a systemd user service. After a successful smoke test it requests user lingering, which permits **all** enabled services for that account to start at boot and survive logout. Check the printed Linger value.

```bash
umask 077
dest="$HOME/substrate-pi5/live"
mkdir -p "$dest"
install -m 700 "$server" "$dest/inkling-pi5"
install -m 600 live.py residency.py experiment.py check_live.py activate.sh substrate-inkling.service "$dest/"
bash "$dest/activate.sh"
```

The service requests a real 65,536-token context for Hermes. Only the smaller 2,048-token experiment is established by the first Pi result. Long prompts may create significant memory pressure. The check requires a valid context, the four baseline token IDs and a profile update. Read the last service errors with `journalctl --user -u substrate-inkling -n 30`.

On the client use a Python environment with Hermes Agent's `run_agent` importable. Set `HERMES_HOME` to a new private directory and use an SSH alias already configured with the Pi's verified host key and Tailscale address. The test uses the installed Hermes runtime and synthetic model replies. The next command uses the live Pi.

```bash
export HERMES_HOME="$HOME/.substrate-pi-hermes"
export NO_PROXY=localhost,127.0.0.1
python mock_chat.py
python tunnel.py my-pi -o StrictHostKeyChecking=yes
```

Ask Hermes to use multiply for 17 times 23. Check for a tool result of 391, then ask which inputs it used. Enter `/new` and ask a different question. Use `/exit` to disconnect. Check `cat ~/substrate-pi5/status.json` on the Pi before and after each conversation. The positions counter should increase across chats and survive a service restart.

### Client tools and observation

The client also exposes read-only repository metadata, three recent default-branch commits and the signed-in user's latest visible GitHub push. Edit REPOS in pi_tools.py to change the two permitted repositories. The laptop needs an authenticated GitHub CLI for these reads. The model supplies a repository name only. The client owns all API paths, uses GET and sends the tool result to the Pi. Treat private repository data as sensitive.

| Command | What it does |
| --- | --- |
| /tools | Show the current tools and repository list |
| /push Math-To-Manim | Query up to 300 recent repository events for the signed-in user across branches and tags |
| /repo Substrate | Print metadata for the repository |
| /commits Substrate | Print recent commits with committer dates |
| /status | Show positions and updates from the existing service |
| /resume | Load up to eight saved turns on this client |
| /new | Start fresh while keeping the Pi profile |
| /forget | Remove this client's recent.json and reset chat. Hermes logs and the Pi profile are separate. |

Slash commands execute locally outside the model and stay out of chat history. After checking /push, ask "When did I last push Math-To-Manim?" and look for github_push. GitHub events can be delayed or missing. The client prints the retrieved event as evidence. A missing event leaves the push time unknown. Never infer it from a commit date. Set PI_MAX_TOKENS before launch to configure the per-response limit (64-4096, default 2048). A turn permits six model iterations and at most six tool executions.

Keep one active client for attribution. Under HERMES_HOME/pi-client, recent.json holds the latest eight successful user/answer pairs in plaintext. A subsequent successful chat replaces the saved conversation. phases.jsonl records timings and the five highest estimated layer/expert (and slot/expert) contributions per interval, without message content. The tunnel samples the shared rolling profile at turn start, before and after tool execution and after the answer. It subtracts the decayed prior scores from the service's fast 256-position horizon so long-term monthly scores do not skew per-turn phase attribution. Sampling waits briefly for checkpoints. Late writes or other clients can mix intervals. An interval without a new checkpoint has no position estimate. Model-to-tool includes prompt processing, and tool execution itself runs on the laptop. These observations cannot identify individual reasoning tokens or establish correctness.

Run `python -m unittest test_tools test_live test_profile` for offline tests. The separate `python mock_chat.py` uses Hermes with simulated model responses and GitHub events.

### Checking the model's interpretation

The `github_push` line shows the raw tool result. The `Hermes>` line shows the final response returned by Hermes, which the client also saves for follow-ups. The client preserves that response even when a tool failed or the model skipped the lookup. Compare the answer with the actor, ref and UTC timestamp in the tool output. Check that missing evidence stays unknown. A successful lookup alone establishes only retrieval.

### What persists

The observer writes IDs to a private named pipe. The reader aggregates complete sets of 48 visits by logical slot (`0..47`), preserving separate distributions for all three core passes. It checkpoints after at least 32 processed positions or a quiet interval, updating two exponential moving averages in `rolling.json`: a fast session horizon (`2^(-n/256)`) and a slow 30-day horizon (`2^(-n/65536)`). For physical storage advice, it blends `0.3 * fast + 0.7 * slow` and sums slots onto their physical `(layer, expert)` projections (`entries`), automatically upgrading earlier layer-only `rolling.json` files in place. All clients using this server share one profile. Cached prompt positions that skip computation produce no new observations.

The planner reuses the rolling profile at startup and issues up to 128 MiB of hints per refresh when memory permits. This policy also observes the baseline startup check. It leaves router decisions and model parameters intact. The Pi stores aggregate expert scores in `rolling.json` and operational counts in `status.json`. The client may keep separate Hermes history and logs. A new chat clears the supplied conversation history while retaining the Pi profile.

Stop and disable with `systemctl --user disable --now substrate-inkling`. To start over, archive rolling.json and status.json while stopped. Leave user lingering unchanged if other services depend on it. Otherwise, if this install first enabled it, restore the prior setting with `loginctl disable-linger "$USER"`.

## Keep a local endpoint running without the observer

From the Pi shell after the experiment, run the following in the foreground. Use Ctrl+C to stop.

```bash
MINI_DEMAND_PAGE=1 "$server" -m "$model" --host 127.0.0.1 --port 18095 \
  --load-mode mmap --no-repack --no-warmup --fit off -ngl 0 -np 1 \
  -c 2048 -b 64 -ub 32 -t 2 -tb 2 --no-mmproj --no-webui
```

This standalone invocation has no API key and is local to the Pi. It uses ordinary paging. The optional advisory policy is exercised by the experiment runner. Do not expose an unauthenticated endpoint to the network.
