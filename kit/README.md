# Build a Substrate inference kit

Take a Raspberry Pi from an empty workbench to a model you can inspect, change and restore. The first live task is small enough to check by eye. Which character in `6EQUJ5` marks the peak? Compare the first token from INTELLECT-4 before and after loading a 25,280-byte edit, then remove it. Did a simple arithmetic answer change too?

[Teaching plan](CURRICULUM.md) · [Research roadmap](../ROADMAP.md) · [Phase 11 evidence](../11-conditional-weight-editing/results/pilot01.json)

## Start here

| What you have | What works | What it proves |
|---|---|---|
| Laptop, Python 3.11+ and this checkout | `replay` | Recompute published decisions without weights or accounts |
| Internet access and about 11 MB of free space | `fetch` | Download and verify the tokenizer and one compatible overlay from Hugging Face |
| Linux host and 70 GB free on NVMe | `python3 kit/weights.py /mnt/nvme/intellect4` | Assemble and check the 64 public parts on one drive |
| Matching local store and a 16 GB Pi 5 | `check`, then [trace a prompt](#trace-your-own-prompt) or run `live` | Run the actual model, test an edit against a control and verify rollback offline |
| Optional Prime account | [Hosted comparison and GPU lab](CURRICULUM.md#6-compare-the-local-engine-with-prime-intellect) | Explore a separate runtime or compute a new candidate edit |

**Choose the right download.** [INTELLECT-4-Substrate-Store](https://huggingface.co/HarleyCooper/INTELLECT-4-Substrate-Store) is the mixed-precision Pi store. The [Pi trace archive](https://huggingface.co/HarleyCooper/INTELLECT-4-Substrate-Pi5) contains evidence, the [patch release](https://huggingface.co/HarleyCooper/INTELLECT-4-SUBPATCH1-ThirdSurface) contains overlays, and the [BF16 GGUF archive](https://huggingface.co/HarleyCooper/INTELLECT-4-BF16-GGUF) is a different 568.84 GB conversion. Only the store and the two small files from `fetch` are needed for the live weight demo.

Run the commands from the repository root. Start with the default branch.

```sh
git clone https://github.com/HarleyCoops/Substrate.git
cd Substrate
git rev-parse HEAD
python3 -B kit/lab.py replay
python3 -B kit/lab.py fetch
```

The replay reads eight published held-out pairs. Look for **3/8 openings, 2/8 phrases and 4/6 unwanted activations** for the spinor gate. The fetch command uses the two public repositories pinned in [lab.py](lab.py). It verifies SHA-256 before saving and refuses to replace a mismatched existing file. The default lab directory is `~/substrate-lab`. Pass the same `--dir PATH` to fetch, check and live to relocate it. Use paths without whitespace.

## Parts for one station

| Qty | Part | Selection guidance |
|---:|---|---|
| 1 | [Raspberry Pi 5](https://www.raspberrypi.com/products/raspberry-pi-5/) with 16 GB RAM | Reference board for the full lab. The hand-written engine targets 64-bit Arm with dot-product instructions. |
| 1 | Raspberry Pi 27 W USB-C supply | Use the regional plug and the board manufacturer's recommended supply. |
| 1 | Raspberry Pi Active Cooler | Fit it before the storage board. Allow clearance for the fan. |
| 1 | [Standard M.2 HAT+](https://www.raspberrypi.com/products/m2-hat-plus/) with ribbon, header, standoffs and fasteners | One proposed build. Its supported NVMe lengths are **2230 and 2242**. A 2280 drive needs a different compatible carrier. |
| 1 | 1 TB M-key NVMe SSD, matching the carrier | Reference capacity, with room for staging, a second copy and experiment outputs. Verify the SSD's length, interface and power requirements before ordering. |
| 1 | 64 GB microSD card and reader | Suggested separate boot media for Raspberry Pi OS Lite 64-bit. It keeps OS setup independent of the weight disk. |
| 1 set | Open frame or matching enclosure, network access and a terminal | Use SSH from a laptop or attach a display and keyboard. The live lab can run disconnected. |

The tested machine uses a Pi 5, 16 GB RAM, 64-bit Linux and 1 TB NVMe. The specific HAT, SSD and enclosure combination above is a proposed shopping list. Verify mechanical fit on a second build before bulk purchases.

### Assembly and first boot

1. Use [Raspberry Pi Imager](https://www.raspberrypi.com/software/) on the intended boot card. Configure a user and SSH if needed. Confirm the target before writing. Boot and check access before adding storage.
2. Shut down, disconnect power, and follow the [manufacturer's assembly instructions](https://www.raspberrypi.com/documentation/accessories/m2-hat-plus.html). Secure the cooler, ribbon, standoffs, HAT and compatible drive. Keep the fan clear.
3. Boot and identify the NVMe by model and capacity. Use a mounted Linux filesystem for the lab. If the drive is blank, follow the [storage guide](https://www.raspberrypi.com/documentation/computers/configuration.html#external-storage) first. No kit command partitions or formats a disk.
4. Check the architecture, CPU flags, available memory, mount and space. Leave room for the file, temporary snapshots and OS. Close other memory-heavy workloads first.

```sh
uname -m
grep -m1 asimddp /proc/cpuinfo
free -h
lsblk -o NAME,MODEL,SIZE,FSTYPE,MOUNTPOINTS
df -h "$HOME"
```

## Obtain the local weights

**Direct download** · On the connected Pi or a Linux staging machine, use a writable NVMe directory on a filesystem such as ext4. Confirm the intended drive is mounted and has at least 70 GB available before starting. The destination below is an example.

```sh
df -h /mnt/nvme
python3 kit/weights.py /mnt/nvme/intellect4
```

The [downloader](weights.py) retrieves the [release manifest](https://huggingface.co/HarleyCooper/INTELLECT-4-Substrate-Store/blob/main/store.json), pins all 64 parts to one revision and checks the assembled file against the complete digest embedded in the kit. It streams into a single `.partial` file and verifies before installing the final name. Run the same command to resume. Completed parts are checked locally. Damaged or incomplete parts download again. The script never replaces an existing store. If you already have the store you can verify it offline with `python3 kit/weights.py /mnt/nvme/intellect4 --verify-only`.

**Classroom path** · Download once, then copy the verified file locally to each station with the upstream license notices. Keep the original read-only. Students fetch the tokenizer and patch separately. Record the engine commit, filenames and digests. The demo requires neither a cloud credential nor a GPU on the Pi.

**Rebuild path** · The [conversion runbook](../08-intellect4-pi5/pi/RUNBOOK.md) describes the large-host route from [Prime Intellect BF16 weights](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16) through a calibration matrix, mixed IQ1_S/Q8 quantization, GGUF packing and verification. Its planning estimate is at least 1.3 TB of workspace on the conversion host. The [calibration records](../08-intellect4-pi5/calibration/2026-12-20/) describe inputs. They do not supply a guaranteed byte-identical rebuild. A different calibration, quantizer or packing revision may need a newly compiled patch. Preserve the binding check.

| Artifact | Reference identity |
|---|---|
| Local `SUBI4ST` v1 | `intellect-4-i4-iq1s-q8.store`, 67,912,630,272 bytes |
| Complete store SHA-256 | `2a8e33453322bea68efe7fa2f8fc4f1d30dde7827d50ea94388fb9a33a3584b6` |
| Internal manifest SHA-256 | `fc68abb446c6cf3edac2a352f2413b09587bcc1278331ae37d43b45df6ead56a` |
| Tokenizer | [PrimeIntellect/INTELLECT-4 at 443d0b7](https://huggingface.co/PrimeIntellect/INTELLECT-4/tree/443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57) |
| Edit | [wow_peak_u_shared.subp](../08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/patches/wow_peak_u_shared.subp), shared expert, layer 42, rank 1 |

The [file layout](../08-intellect4-pi5/store/FORMAT.md) lets the engine read routed expert weights from NVMe into a bounded cache. The entire 284B-parameter model does not fit in RAM. The live lesson uses a 2 GiB expert cache, FP32 key/value state and six routed experts per layer. Expect minutes for the demonstration. A small patch still requires model inference.

## Trace your own prompt

Start on any laptop with Python 3.11+. Run `python3 kit/trace_answer.py` for the [recorded Pi run](trace-example.json). Add `--all-layers` for all 43 routing decisions per token or `--layer 12` to focus on one. These options change which routes are displayed. The shared activation probe stays at layer 42.

For **live local inference**, first complete the [installation and store check](#run-the-live-test) below. Activate the same Python environment and set `STORE`. Then run the following on the Pi.

```sh
make -C 11-conditional-weight-editing all
unshare -Urn python -Bu kit/trace_answer.py --store "$STORE" --prompt '17 * 23 =' --tokens 2
```

Replace the prompt with your own text. The engine uses raw completion with a fixed budget of 1–32 tokens, including any special tokens. Input and output together must fit in 255 tokens plus the start token. Omit `unshare -Urn` on systems without user namespaces and disconnect networking for an offline check.

| Answer so far | Layer 42 routed expert IDs | Largest shared channel by magnitude | Time for this step |
|---|---|---|---:|
| One space | 147, 177, 84, 217, 45, 47 | 422 at +68.47 | 18.58 s |
| ` 391` | 27, 186, 147, 248, 155, 252 | 655 at +64.55 | 14.98 s |

This capture on **intellect39-1** took another 40.21 seconds to prefill the prefix. It was a separate run from the rollback lab below. Timing varies with storage activity and cache state.

Each row describes the computation that predicted that token. The router selects six experts per layer. In parallel with those experts, the shared expert contributes to every step. At its layer 42 down projection, the [probe](../11-conditional-weight-editing/gate.S) reads 2,048 input values. The script reports their Euclidean norm and the five largest channels by absolute value, keeping their signs. Expert IDs and channel indices belong to different sets. Neither measurement alone explains why the answer was chosen.

The probe uses a loaded patch as a measurement point, always bypasses the edit and checks for zero applications after every token. To keep a local record add `--save "$HOME/substrate-lab/my-trace.json"`. Use a new filename. The JSON contains the prompt, token IDs, answer, timings, all routes and activation summaries. Keep personal traces private. Raw activation vectors and the attention cache stay out of the file.

## Run the live test

Install on the Pi while connected. The reference environment used Python 3.13, NumPy 2.5.5 and tokenizers 0.23.3. PyTorch is only needed for the later controller experiments. Set `STORE` to the actual file on your NVMe.

```sh
sudo apt-get install git make binutils python3-venv
python3 -m venv "$HOME/substrate-lab/venv"
. "$HOME/substrate-lab/venv/bin/activate"
python -m pip install numpy==2.5.5 tokenizers==0.23.3
make -C 08-intellect4-pi5 all check
export STORE=/mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.store
df -h "$STORE"
python -B kit/lab.py check --store "$STORE" --full
```

`check` checks the two small files, file length and internal manifest. `--full` also reads all 67.91 GB. Run it after staging or replacing a drive. If a digest differs, stop and check the source revision. No command silently downloads a replacement store.

On Linux with unprivileged user and network namespaces, isolate the experiment and record its output. Alternatively disconnect networking and run the same Python command without `unshare -Urn`.

```sh
set -o pipefail
unshare -Urn python -Bu kit/lab.py live --store "$STORE" | tee "$HOME/substrate-lab/live.log"
```

Each prompt gets a fresh unedited prefix snapshot. The script reuses that state for three calls, first with no edit, then with the overlay, then with the overlay cleared. It compares the first decision across all 129,280 FP32 scores byte for byte and checks generated token IDs. Temporary KV state and logits are removed at exit. The test stops on a mismatched target, control or rollback.

| Probe | Baseline | With the same edit | Cleared |
|---|---|---|---|
| Peak in `6EQUJ5` | `6` | `U` | `6` |
| First two tokens after `17 * 23 =` | ` 391` | ` 391` | ` 391` |

This checks one first-token correction and one unrelated control. It does not establish reliable reasoning or preservation across a domain.

### A measured classroom example

[Full terminal output](pi5-run.txt) · Pi 5, 16 GB, Linux 6.18.65+rpt-rpi-2712, engine source at `28a9411c5a0e71e7df59be61d52367c245282cad`. The engine SHA-256 was `122a1c8aa6c6f4afb09dac977a3a2baa0b1f7e710dcbfa14e1a611e74168f41c`. We checked the full store separately with `sha256sum` before running `live` in a new network namespace. The message about skipping the payload scan refers to the second, quick check inside `live`.

The peak probe took 101.4 seconds to prefill on this run. The arithmetic probe produced IDs `[223, 23005]` each time. The first token's probability shifted from 0.961108 to 0.960497 with the patch, then returned to 0.961108 after clearing. Both rollbacks matched all first-step scores exactly. This single ordered trial includes cache effects. Its timings do not measure patch overhead.

The [next lessons](CURRICULUM.md) test where this claim breaks.

## Explore in a browser

After the command-line run has exited, use the same virtual environment, lab directory and store. Keep the workbench on loopback. From another computer, forward port 8788 over SSH. The workbench writes snapshots to the lab directory, so use a separate directory for each trusted experiment.

```sh
python -B 08-intellect4-pi5/edit/workbench.py --store "$STORE" \
  --tokenizer "$HOME/substrate-lab/tokenizer.json" \
  --edit-dir "$HOME/substrate-lab" --host 127.0.0.1 --port 8788
```

Open [the local workbench](http://127.0.0.1:8788). The minimal kit supplies one patch. Use the custom prompt field. The [full Phase 08 verification suite](../08-intellect4-pi5/edit/) uses additional patches and ledgers.
