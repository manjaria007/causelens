# Review of the standalone 0.1.9 run

Reviewed by Codex on November 28, 2026. The raw [session read-back](detective-temporary-session.json) and screenshot are preserved unchanged.

## What this establishes

The earlier [standalone installation record](../standalone-install-0.1.8/) documents Discover installation from `manjaria007/causelens-crew-app`, app-only trust, dev mode off and the fifteen-tool MCP probe. The 0.1.9 record documents updating that install and making seven completed MCP calls from a fresh Temporary Detective chat. The create and send requests and the slot before and after all specify Temporary mode.

Published commit `d4c767a0282d9309ecaa85b49853b4eae70b061c` changes only `app.json`, the Detective prompt and `SOURCE.json`. All original non-README app files match declared source commit `bb94a6cd61f866197c4762991f8ff0d58844fb50`, subtree `21343e0197dfea8a64a0d063c38e57d38cfc263e`. The three generated prompts reproduce exactly; no analytics, MCP runtime, simulator, data, steering or built UI changed. The source commit is on the verification branch until merged; the provenance does not claim otherwise.

The new answer hands off both matched events with their tool descriptions and does not repeat the unsupported Apple Pay–Safari explanation from 0.1.8. It reports when and where the change occurred and quotes the tool's insufficient strength for causal attribution. This is evidence of successful installation and native tool use, not proof that every model-generated sentence is faithful.

## Two remaining narrative errors

| Raw answer | What the tools establish | Accurate wording for a separately labelled, human-reviewed explanation |
|---|---|---|
| "2026-09-20 was dropped as a likely tracking fault." | `possible_tracking_issue`; the exclusion disclosure says flags mark possible data issues, not confirmed ones. No probability justifies upgrading "possible" to "likely". | "2026-09-20 was flagged as a possible tracking issue and excluded. The issue is not confirmed." |
| "Not established: Whether the weekday mix differs between windows" | `weekday_mix_difference` is `0.1050228310502283`; the tool explicitly says the windows' weekday mixes differ. Its caveat concerns how much weekday seasonality may explain. | "The weekday mix differs between windows. Whether, and how much, that difference explains the conversion change is not established." |

These corrections are review annotations, not a new agent answer. Exact numerical matches do not establish that qualitative claims or uncertainty labels are correct. Crew stores some tool rows truncated at 8,000 characters; replay checks are distinct from the stored native transcript, as the notes disclose.

## Use in the submission

The install, trust, MCP probe and Temporary-mode checks are complete and need no repetition for this publication. Retain both versions' evidence, including the failed wording. The two errors limit claims about narrative grounding; do not describe this run as perfectly grounded or fully compliant with the scientist rules.

Use the tool's labels and reviewed wording in narration. Do not silently edit the transcript or present the corrections above as a fresh native response. A recording that contains the raw answer must preserve that distinction. No further prompt release or repeated model runs were made as part of this review; a clean repeat would not establish a general guarantee.
