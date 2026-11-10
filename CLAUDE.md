# CLAUDE.md — private Hailo-10H fork of llama.cpp

This checkout is a **private experiment** (Hailo-10H backend on a Raspberry Pi 5). Nothing here is meant for upstream.

IMPORTANT: [AGENTS.md](AGENTS.md) is the upstream contribution policy. Its contribution rules (AI-disclosure, "no PRs to
ggml-org", issue/PR etiquette) do **not** apply to this fork, because nothing is ever sent to upstream. Its coding-style
guidance (formatting, naming, minimal diffs) is still a good default.

## Remotes and branches
| Remote | URL | Use |
|---|---|---|
| `hailo` | github.com/nayukinet-AI-Lab/llama.cpp (**private**) | our fork: push and open PRs here |
| `upstream` | github.com/ggml-org/llama.cpp | read-only (push URL is `DISABLE`); only for `fetch`/backports |

- `hailo-backend` — the integration branch (default branch of the private repo). Keep it working.
- `master` — mirror of `upstream/master`; do not commit to it.
- Work happens on **topic branches cut from `hailo-backend`**, named `hailo/<topic>` (e.g. `hailo/server-test`).
  Land results with a **PR into `hailo-backend`** on the private repo:
  `gh pr create -R nayukinet-AI-Lab/llama.cpp --base hailo-backend --head hailo/<topic>`
  Never open a PR or push to `ggml-org`; never `--base master` against upstream.
- Direct pushes to `hailo-backend` are only for repo housekeeping (docs, CLAUDE.md) when the user says so.
- Backporting upstream: `git fetch upstream`, fast-forward `master`, then merge/rebase `master` into `hailo-backend` via a PR.
- GitHub Actions is **disabled** on the private repo on purpose (the org's self-hosted runners belong to other repos;
  do not touch org-level runner or Actions settings). Run builds/tests locally.

## Traceability: record work in Issues
Every piece of work is tracked in an Issue of the private repo (`gh ... -R nayukinet-AI-Lab/llama.cpp`).
- Before starting something new, make sure an Issue exists; if not, create one (what / why / checklist, in Japanese).
  Ideas and follow-ups found during work also go into Issues instead of being lost in chat.
- Branch: `hailo/issue-<N>-<short-topic>`. Commit messages and the PR body mention `#<N>`; the PR says `Closes #<N>`.
- Post findings, measurements and decisions as Issue comments (not only in the PR), including failures and dead ends.
- Plan first: for non-trivial work, state the plan (files, risks, how it will be tested) and wait for the user's go-ahead
  before implementing. Small doc fixes can go straight to a PR.
- Anything that loads the HEF on the Pi: tell the user what will run and the expected memory use before running it.
- Quality gate (Actions is off, so run locally): the build passes; for backend changes also run the PoC repo's
  `tests rollback` and `scripts/hailo-server-smoke.sh`. Report the results in the PR.
- Docs and Issues are written in Japanese; keep this file in English.

## Commits
- Author: `yohei tamai <tamai@ange.ne.jp>` (check `git config user.email`). Do not use the company or noreply address.
- Do not commit the user's untracked files (`alice-*.sh`, `bin/`, ...) or build directories; stage files explicitly.
- Ask before pushing anything outside the private `hailo` remote, deleting branches, or force-pushing shared branches.

## Hailo backend (what lives where)
Docs: `docs/hailo.md` (usage, limits), `docs/hailo-10h-backend-research.md` (research + measurements).
Code: `src/models/hailo.cpp`, `src/llama-memory-hailo.*`, `src/llama-hailo.*`, `src/hailo/hailo_llm.hpp`,
`scripts/hailo-make-stub-gguf.py`. Standalone PoC and test tools: github.com/nayukinet-AI-Lab/hailo-llm-poc
(`/home/tamai/develop/hailo-llm-poc`).

Build in a dedicated dir (never the user's `build/`):
`cmake -S . -B build-hailo -DLLAMA_HAILO=ON -DCMAKE_BUILD_TYPE=Release` then `nice -n 19 cmake --build build-hailo --target <t> -j3`.

## Running on the Pi — read before executing anything that loads the HEF
The Pi has 8 GB RAM. Loading the HEF peaks at ~6.9 GB (≈4.5 GB stay resident) and previously froze SSH.
- **Always** run Hailo jobs through the PoC repo's wrappers, from `/home/tamai/develop/hailo-llm-poc`:
  `SAFE_RUN_PATTERN="<exe name>" ./safe-run.sh -m 150 -t <sec> -- ./run-capped.sh 6G -- <command>`
  (`safe-run.sh` = memory watchdog, `run-capped.sh` = `sudo systemd-run` cgroup cap; passwordless sudo is set up).
- Prefer the patched libhailort (`patches/` in the PoC repo; build in `/home/tamai/develop/hailort-build`): add
  `-- env LD_LIBRARY_PATH=/home/tamai/develop/hailort-build/build/hailort/libhailort/src <command>` to the wrapper.
  Peak host memory drops from ~6.9 GB to ~2.4 GB for Qwen2.5-1.5B. Keep the wrappers anyway.
- Only one HEF-loading process at a time; hailo-ollama must not be running. Check with `pgrep -a 'hailo|llama'`.
- Never run two model loads in parallel, never run builds with more than `-j3` while a model is loaded.
- Context is limited to 2048 tokens on the device; going past it corrupts the output.
- Ask the user to keep a second console open before long or risky runs.
