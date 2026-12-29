# SUBPATCH1 launch drafts

Sources include the [Pi results and limitations](README.md), the [seven Dakota probes](pi5_dakota_duha_transfer.json), the [interim Wow! comparison](pi5_wow_prefix_snapshot.json) and the [H200 suite](alphaedit_h200_results.json). The final three-person illustration in the film describes a proposed test. The measured Dakota patch uses one sentence.

## Media

- Post 1 and Reddit · [43-second film](https://github.com/HarleyCoops/Substrate/releases/download/subpatch1-third-surface-2026-12-29/third_surface_gradients_720p30.mp4)
- Post 3 · [Contact sheet](https://github.com/HarleyCoops/Dakota1890/blob/main/docs/experiments/dakota-weight-editing-pi5/film/third_surface_gradients_contact_sheet.png)

## X thread

### Post 1/7 (239 characters)

A 284B model running on our 16 GB Raspberry Pi 5 got the book right and the person wrong.

We fit a 120.8 KiB edit to one Dakota sentence. It changed the answer about the book, then worked on a horse. The most revealing test kept the book.

### Post 2/7 (221 characters)

In Riggs's Dakota grammar, “wowapi waŋ duha” means “thou hast a book.” INTELLECT-4 wrote “he has a book.”

With the edit, it wrote “thou hast a book.” On two new prompts it wrote “thou hast a horse” and “thou hast money.”

### Post 3/7 (249 characters)

An H200 compiled the edit. The Pi applied it in ARM64 assembly while the 67.91 GB model file stayed read-only.

We used the 896 directions with the least activation energy in a sample of 2,764 tokens. Could an edit there still break a nearby answer?

### Post 4/7 (232 characters)

We changed just the verb. Before the edit, the Pi gave “I have a book” for bduha and “he has a book” for yuha. Afterward, both became “thou hast a book.”

All five duha prompts got the opening we wanted. Both person controls failed.

### Post 5/7 (239 characters)

Our Wow! signal test had a different surprise. In 6EQUJ5, U is the peak.

On a 29-token prompt the Pi favored 6. A 24.7 KiB edit flipped it to U. In a preliminary replay with 269 tokens of the visible answer, U already led before the edit.

### Post 6/7 (267 characters)

With three edits loaded, the Pi still gave 391 for 17 × 23 and continued Li Bai’s poem token for token. Clearing the edits and restoring the test prefix recovered all 129,280 scores.

Next we’ll test whether fitting all three persons protects the two answers we lost.

### Post 7/7 (137 characters)

The ARM64 engine, solver, test prompts and patch files are here.

https://github.com/HarleyCoops/Substrate
https://github.com/HarleyCoops/Dakota1890#can-intellect-4-learn-dakota
https://huggingface.co/HarleyCooper/INTELLECT-4-SUBPATCH1-ThirdSurface

## Hacker News

**Show HN – Reversible weight edits for a 284B model running on a Raspberry Pi 5**

https://github.com/HarleyCoops/Substrate

### First comment

We built a freestanding ARM64 inference engine for INTELLECT-4 on a 16 GB Pi 5. A 67.91 GB model file lives on NVMe. The router selects six experts per layer, and the Pi reads the weights it needs. We wanted to find out how small a change we could make to a wrong answer and how far that change would spread.

An H200 computes low-rank updates offline. The Pi checks that each patch matches the base store, then adds the update at inference time. A shared-expert patch applies at every position. A routed patch only contributes when the router selects that expert.

Our clearest failure came from a 120.8 KiB patch fit to one Dakota sentence. It corrected “he has a book” to “thou hast a book” and gave the same opening on three new noun prompts. When we kept the book and changed the verb to first or third person, the model lost both previously correct answers.

A stack of three patches passed eight control prefix checks on the H200. Only six of the eight continuations were identical. On the Pi, our arithmetic and poetry controls matched token for token. The two failed Dakota controls are why we now want to test close variants of the input alongside unrelated tasks.

[Solver](https://github.com/HarleyCoops/Substrate/tree/main/08-intellect4-pi5/edit) · [Measurements](https://github.com/HarleyCoops/Substrate/tree/main/08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5) · [Adapters](https://huggingface.co/HarleyCooper/INTELLECT-4-SUBPATCH1-ThirdSurface)

## Reddit · r/LocalLLaMA

**A 24.7 KiB edit changed a 284B model’s answer on my Raspberry Pi 5. So did giving it more context.**

### First comment

The Pi originally said the Wow! signal peaked at the first character of 6EQUJ5. It should have picked U. On a short prompt ending just before that decision, the base model gave 6 a 93.62% probability. With the shared expert patch, U got 98.92%.

Then we replayed the visible answer from the beginning. In the first-step scores from that longer prompt, U was already ahead at 53.95%. The edit raised it to 99.88%. This replay leaves out the original tool exchange and sampling state, so we can only compare the next prediction on these two prompts.

We also tried a one-sentence Dakota edit. It carried “thou hast” from a book to a horse and money. It also overwrote “I have” and “he has” on two matched controls. The film shows the idea behind a follow-up using three contrasting examples. We still need to test that edit on new sentences.

[Pi experiments](https://github.com/HarleyCoops/Substrate/tree/main/08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5) · [Dakota1890](https://github.com/HarleyCoops/Dakota1890#can-intellect-4-learn-dakota) · [Patch files](https://huggingface.co/HarleyCooper/INTELLECT-4-SUBPATCH1-ThirdSurface)
