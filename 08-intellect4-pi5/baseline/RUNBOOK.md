# Gate 1 runbook: reference baseline on the Pi 5

Goal: run the pinned reference llama.cpp on an existing DeepSeek-V4-Flash GGUF
on the Pi, and return one JSON file with the measurements.

You run one command on the Pi (step 3). Steps 1 and 2 prepare the files on a
machine that has network access, because the Pi has none.

Times in this runbook are **estimated**. No step was run on a Pi.

## What you need

| Item | Value |
|---|---|
| Pi | Raspberry Pi 5, 16 GB, 64-bit OS, NVMe mounted (examples use `/mnt/nvme`) |
| Packages on the Pi | `git`, `cmake`, `g++`, `python3` (the v1 build used the same) |
| Free NVMe space | 90 GB for the primary model, plus 62 GB if you also run the second model |
| Swap | Leave it as it is. The script records swap use. |

## Step 1 (networked machine): get the reference source

```bash
bash 08-intellect4-pi5/baseline/fetch.sh /tmp/i4
```

Output: `llama.cpp-7e99755453eb8bde3054c969bc737ae8c5433268.tar.gz` (about
42 MB, measured) and its `.sha256` file. Copy the two files and this
repository to the Pi.

If the Pi has network access for the build, skip this step. `build.sh` then
fetches the pinned revision itself.

## Step 2 (networked machine): get the model

Primary model, 82.54 GB in 3 files (measured):

```bash
hf download unsloth/DeepSeek-V4-Flash-0731-GGUF --include "UD-IQ1_S/*" --local-dir /mnt/nvme/models
```

Check the files after the copy to the NVMe:

```bash
cd /mnt/nvme/models/UD-IQ1_S && sha256sum *.gguf
```

```
2fa152e25a14500e42e6d98f20d200eec1e945f34dc1cfb981b651b9c86b97be  DeepSeek-V4-Flash-0731-UD-IQ1_S-00001-of-00003.gguf
e9fc77544cd48aa0c31fbf32fdf5432f2b560b92a9aeffd9f690d99867cf0e5f  DeepSeek-V4-Flash-0731-UD-IQ1_S-00002-of-00003.gguf
fd99d5cd0503d668b6febc2eedcc9db68e264cfb79dd355efc88c15eabe4248d  DeepSeek-V4-Flash-0731-UD-IQ1_S-00003-of-00003.gguf
```

Optional second model, the 61.5 GB file that the brief names
(`persadian/DeepSeek-V4-Flash-IQ1_S-XL`, file `DeepSeek-V4-Flash-IQ1_S-XL.gguf`,
SHA-256 `b049d1eb34c068f19ab007b33c22a7d758b578bf2b10d9276e79654f85d35047`).
It is not verified that the reference loads this file. If it does not load,
the JSON has `"status": "failed"` and the last lines of the server log.

## Step 3 (Pi): build and measure

For a cold measurement, empty the page cache first (optional, needs root):

```bash
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
```

The one command. With the source archive from step 1:

```bash
I4_LLAMA_SOURCE=/mnt/nvme/llama.cpp-7e99755453eb8bde3054c969bc737ae8c5433268.tar.gz JOBS=4 bash 08-intellect4-pi5/baseline/run.sh /mnt/nvme/models/UD-IQ1_S/DeepSeek-V4-Flash-0731-UD-IQ1_S-00001-of-00003.gguf
```

For a split model, give the first file. The reference finds the other files.

What the command does:

1. `build.sh` builds `llama-server` at the pinned revision, CPU only, for
   `armv8.2-a+dotprod`, and installs it as `baseline/build/llama-server-i4`.
   A second run does not build again.
2. `measure.py` starts the server with `--load-mode mmap` and
   `I4_DEMAND_PAGE=1` (no full-file prefetch), sends the fixed prompt
   `The capital of Canada is` as token IDs, and generates 8 tokens with
   greedy sampling (`temperature 0`).
3. It writes `baseline-result.json` in the current directory and prints
   `PASS baseline measured`.

Return this file: `baseline-result.json`.

The server log is in the `session-*` directory that the script prints. Send
it only if the status is not `complete`.

### Expected run time (estimated)

| Part | Time |
|---|---|
| Build with `JOBS=4` | 15 to 30 minutes. Use `JOBS=2` if the Pi gets too hot. |
| Model load | Below 2 minutes. The loader maps the file and reads only the tensors that it must. |
| Prompt and 8 tokens | 2 to 30 minutes. Each token needs about 1.7 GB of expert data from the NVMe if nothing is in the page cache. |

During the run, the script prints one line each 30 seconds with the phase,
the major page faults, the bytes read and the RSS. If these numbers increase,
the run is alive.

### How to abort

Press `Ctrl-C` one time. The script stops the server, writes
`baseline-result.json` with `"status": "aborted"`, and exits. If the server
process is still there after that:

```bash
pkill -f llama-server-i4
```

Abort if no token arrives in 2 hours, or if the Pi does not respond to input
(heavy swap). The script also stops by itself after `--timeout` seconds
(default 21600).

### Options

Add these after the model path:

| Option | Default | Use |
|---|---|---|
| `--threads N` | 4 | CPU threads for the server. v1 used 2. |
| `--n-predict N` | 8 | Number of generated tokens. |
| `--output FILE` | `baseline-result.json` | Give a different name for a second model. |
| `--disk NAME` | found from the model path | Block device name in `/proc/diskstats`, for example `nvme0n1`, if `storage.disk` in the JSON is `null`. |

## What the JSON holds

| Field | Content |
|---|---|
| `status` | `complete`, `failed` or `aborted` |
| `prompt_token_ids`, `generated_token_ids` | Token IDs |
| `seconds_per_token` | `prompt` and `generation` from the server timings; `prompt_wall` and `generation_wall` from the script clock |
| `per_generated_token` | Seconds, major page faults and bytes read for each token after the first |
| `major_page_faults` | Major faults of the server process, load to end |
| `nvme_bytes_read` | Bytes read from the model disk, from `/proc/diskstats` (all processes) |
| `peak_rss_kb` | `VmHWM` of the server process |
| `swap` | Process peak, system use before and after, pages swapped in and out |
| `pcie_link` | Current and maximum link speed and width from sysfs. For a USB enclosure, the USB speed. |
| `load`, `prompt_phase`, `generation_phase` | Seconds, faults and bytes for each phase |
| `host` | Kernel, page size, CPU, RAM, temperature, and an `io_uring` probe (Gate 3 uses this) |
| `model`, `oracle`, `server_command` | File names and sizes, reference revision, exact server options |

## Known limits

- `nvme_bytes_read` counts all reads from the disk during the run, not only
  those of the server. Do not run other jobs on the Pi during the measurement.
- If the model is on a file system without a block device in sysfs (for
  example an overlay), the script cannot find the disk. Use `--disk`.
- The script was tested on an x86-64 container with a tiny synthetic model.
  It was not run on a Pi.
