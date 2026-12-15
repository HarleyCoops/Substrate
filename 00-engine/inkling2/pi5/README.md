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

## Keep a local endpoint running

From the Pi shell after the experiment, run the following in the foreground. Use Ctrl+C to stop.

```bash
MINI_DEMAND_PAGE=1 "$server" -m "$model" --host 127.0.0.1 --port 18095 \
  --load-mode mmap --no-repack --no-warmup --fit off -ngl 0 -np 1 \
  -c 2048 -b 64 -ub 32 -t 2 -tb 2 --no-mmproj --no-webui
```

This standalone invocation has no API key and is local to the Pi. It uses ordinary paging. The optional advisory policy is exercised by the experiment runner. Do not expose an unauthenticated endpoint to the network.
