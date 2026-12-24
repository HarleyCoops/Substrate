# wa-evidence · Can a model follow a reference instead of a rank?

A fixed two-task control for Prime Intellect verifiers v1. In two manual workspaceAlberta searches from a Raspberry Pi, the same two Alberta notices appeared in opposite orders. This package replays the public fields offline. No current tenders, credentials, model calls, web access, writing to an account, or bid recommendations.

## What the model sees

The prompt and tools are identical in both tasks. Only the order of the two search records changes. Call `search_opportunities(keywords)` with the topic in the prompt, match the buyer and title, then call `get_opportunity_details(reference)` once. The environment only opens the matching returned record. Calls must be sequential. A rejected or repeated request ends the scored path.

## What earns credit

The binary reward requires both actions and three unlabelled lines: the exact reference, the quoted guideline through “guidelines”, and the official source URL. This measures selection and strict formatting, not general procurement expertise. A guess without calls earns zero. A scripted caller that always opens the first row passes only one order even with the correct answer supplied. Passing both does not establish absence of memorization. Keep the package and answer key out of the solver's filesystem.

## Validate locally, without a model

From this package directory in a new Python 3.13 environment:

```sh
uv venv --python 3.13
uv pip install .
.venv/bin/vf-validate wa-evidence --runtime.type subprocess -c 1 -o checks
.venv/bin/python -B -m unittest discover -s tests -v
```

Run from a clean installation. Check both gold (reference path) and noop (untouched task rejected), not just the process exit. The reference check registers the MCP tools and invokes their methods locally. It does not test MCP transport or inference. Real evaluation requires a compatible harness and model.

## Source and limits

The small snapshot projects public notice metadata from Alberta Purchasing Connection via workspaceAlberta (24 December 2026). [ATB Financial notice](https://purchasing.alberta.ca/posting/AB-2026-08042) · [Other notice](https://purchasing.alberta.ca/posting/AB-2026-06988). The short quote is from the detail response, not a separate inspection of attachments. Timestamps document the capture; they are not shown to the solver. This is not a live mirror of either service. Historical outcomes, harness design and constraints: [Substrate](https://github.com/HarleyCoops/Substrate#intelligence-and-the-environment).
