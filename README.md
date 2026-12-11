# Train a Custom 4B Voice Receptionist with Distil Labs + LiveKit

Voice teams usually trade quality against latency: large cloud models add response latency that leads to bad user experience and interruption issues, while small base models break down when conversations go off script, miss tool workflows, or invent details. One quick SFT pass on just 12 synthetic conversations (~$40, ~1 hour) takes Qwen3.5-4B from **40%** to **85%** as a starting baseline (not the ceiling) while keeping time-to-first-token **under 600ms at P95** up to **75 concurrent voice calls** on a single RTX PRO 6000 GPU.

You can train and deploy this model with the [**Distil CLI skill**](https://github.com/distil-labs/distil-cli-skill) for **$40** in **~60 min**. Your agent's tools live once in [`agent/tools.py`](agent/tools.py) as self-contained Python functions — Distil runs them in a sandbox to simulate training conversations and evaluate the model, and [LiveKit](livekit_agent.py) and the [local web UI](web_app.py) wrap the exact same functions. More synthetic data and RL close the remaining gap to frontier models; [Next Steps](#next-steps-closing-the-remaining-edge-cases-with-rl) shows the 3 edge cases this first pass still misses.

---

## Results

### Accuracy

| Model | Pass Rate (mean ± SE) |
| --- | ---: |
| Qwen3.5-4B — base | 40% ± 11% |
| **Qwen3.5-4B — Distil SFT** | **85% ± 8%** |
| GLM-5.3 | 90% ± 7% |
| GPT-6 Luna | 95% ± 5% |
| **Kimi K3.1 Pro — teacher** | **100% ± 0%** |

**Pass rate:** percentage of 20 unseen multi-turn test scenarios where every tool call, confirmation readback, and policy rule held (strict 0/1 pass/fail graded by `zai.glm-5.3-low-thinking`).

This `85%` score reflects a single quick SFT pass on just `12` synthetic conversations covering all 4 tools with no manual filtering (`+45 pts` over base) — a fast starting point rather than the ceiling, with larger training runs and RL closing the gap to frontier models. `GPT-6 Luna` (`95%`) and `GLM-5.3` (`90%`) are accuracy reference runs on the exact same [`agent/test_rollout_specs.jsonl`](agent/test_rollout_specs.jsonl) scenarios outside the `$40` quickstart.

### Latency

| Model | RPS | ≈ Voice Calls | TTFT (P95) | T10 (P95) | Full Reply (P95) |
| --- | ---: | :---: | ---: | ---: | ---: |
| **Qwen3.5-4B — Distil SFT** | **5** | **~25** | **450ms** | **670ms** | **1,600ms** |
| **Qwen3.5-4B — Distil SFT** | **15** | **~75** | **550ms** | **970ms** | **2,400ms** |
| GPT-6 Luna | 1 | — | 1,070ms | 1,220ms | 1,390ms |

Single-call streaming P95 on one dedicated RTX PRO 6000 GPU vs. `GPT-6 Luna` (`90` streaming requests at `1 RPS` on the same 4-tool prompt, `reasoning_effort="none"`, `95.7%` prompt cache hit). See [Latency Results](#latency-results) below for all `0.5–15 RPS` levels and end-to-end LiveKit concurrency benchmarks.

---

## Quickstart

1. **Install the Distil CLI, sign in, and install the coding-agent skill:**

   ```bash
   curl -fsSL https://cli-assets.distillabs.ai/install.sh | sh
   distil auth        # or: distil signup
   distil skill install
   ```

2. **Open Claude Code, Codex, or Cursor and paste:**

   ```text
   Load the distil-cli skill and walk me through https://github.com/distil-labs/hello-world-sft end to end: clone the repo, install requirements.txt, verify agent/ locally, run the SFT workflow (base + Kimi eval, synthetic data, Qwen3.5-4B SFT, eval, deploy — under $50), and help me test the live endpoint in livekit_agent.py and web_app.py.
   ```

End-to-end cost is `$39.77` in `~60 min` wall clock, with the endpoint live at `~36 min`. Dev deployments cost `$5` and stop after `6 hours` or `1 hour` idle; newly linked API keys take up to a minute to activate.

---

## What the Receptionist Does

**Bistro Verbena** is a dinner receptionist built with [4 Python tools](agent/tools.py) and [clear rules](agent/job_description.json):

- **4 Tools:** `check_availability`, `create_reservation`, `lookup_reservation`, and `modify_reservation` — supporting reschedule, update notes, or cancel.
- **Rules:**
  - Open **Tue–Sun 17:00–22:00** with last seating at `21:00`, **closed Mondays**, and no past dates before **Tuesday, `2026-05-12`**
  - Max **8 guests** per booking — refer **9+** guests to `events@bistroverbena.example`, and never split across two tables
  - Always check availability first, read back the booking details, and get an explicit **"yes"** before creating or changing a reservation
  - Verify the guest's phone number before changes or cancellations, keep existing notes when updating, mention the shared kitchen for allergies, and never guess unstated venue details or take credit cards

---

## Latency Results

Voice apps care about two measurements:
- **Single model call:** time to first token (**TTFT**), time to `~10` words (**`T10`**, when TTS can start speaking), and full reply.
- **Full LiveKit turn:** total wait from guest message through `~2` tool calls until text reaches the user or TTS.

### Single-Call Latency (One Dedicated RTX PRO 6000 GPU vs. GPT-6 Luna)

Across **`0.5–15 RPS`**, `Qwen3.5-4B` keeps P95 TTFT under **600ms** and `T10` under 1 second with `0%` errors:

| Model | RPS | ≈ Voice Calls | TTFT (P95) | T10 (P95) | Full Reply (P95) |
| --- | ---: | :---: | ---: | ---: | ---: |
| Qwen3.5-4B — Distil SFT | 0.5 | ~2 | 460ms | 720ms | 1,650ms |
| Qwen3.5-4B — Distil SFT | 1 | ~5 | 490ms | 700ms | 1,700ms |
| Qwen3.5-4B — Distil SFT | 2 | ~10 | 430ms | 610ms | 1,570ms |
| Qwen3.5-4B — Distil SFT | 5 | ~25 | 450ms | 670ms | 1,600ms |
| Qwen3.5-4B — Distil SFT | 15 | ~75 | 550ms | 970ms | 2,400ms |
| GPT-6 Luna | 1 | — | 1,070ms | 1,220ms | 1,390ms |

`GPT-6 Luna` ran `90` streaming requests at `1 RPS` on the same 4-tool prompt (`reasoning_effort="none"`, `0%` errors, `95.7%` prompt cache hit).

**Voice call math:** At `~10s` per turn including speech and TTS and `~2` model calls per turn, each active call uses `~0.2` RPS — so **`5–15 RPS` handles `~25–75` concurrent voice calls** on one RTX PRO 6000 GPU.

### End-to-End LiveKit Latency (Including Tool Calls)

| Model | Parallel Calls | RPS | Calls/Turn | First Text (P95) | T10 (P95) | Full Turn (P95) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B — Distil SFT | 1 | 1 | 2.0 | 1.7s | 2.0s | 3.4s |
| Qwen3.5-4B — Distil SFT | 2 | 2 | 2.0 | 1.7s | 1.9s | 2.3s |
| Qwen3.5-4B — Distil SFT | 4 | 3 | 2.1 | 2.7s | 3.0s | 3.3s |
| Qwen3.5-4B — Distil SFT | 16 | 9 | 2.0 | 2.9s | 3.4s | 4.8s |

---

## Cost & Time

| Stage | Step | Cost | Time |
| --- | :---: | ---: | ---: |
| Base model eval (20 cases) | 1 | $0.65 | 31 min† |
| Teacher eval — Kimi K3.1 Pro (20 cases) | 1 | $4.88 | 8 min |
| Synthetic data generation (8 scenarios on 2 seed rows) | 2 | $28.51 | 13 min |
| SFT training (Qwen3.5-4B, 3 epochs) | 3 | $0.08 | 15 min* |
| Fine-tuned model eval (20 cases) | 4 | $0.65 | 25 min† |
| Deployment (1 RTX PRO 6000) | 4 | $5.00 | 7 min |
| **Total** | **1–4** | **$39.77** | **60 min wall** |

*\*Includes GPU provisioning and ~9 min of training.*
*†Each student eval provisions a dedicated GPU and boots vLLM (~23–28 min provisioning and model load, ~2 min running and judging the 20 conversations). The deployed endpoint was live at 36 min. `agent/train.jsonl` ships 2 verified seed conversations covering all 4 tools so both rollout simulation (`$28.51`) and evaluations (`$0.65` / `$4.88`) price and run directly on `<BASE_DS>`, removing the `$8.57` smoke step from the initial `$48.33` benchmark run. Reference runs for GPT-6 Luna at $0.54 and GLM-5.3 at $4.80 are outside this total.*

---

## Adapt This Repo to Your Own LiveKit Agent

1. **Swap the tools:** replace [`agent/tools.py`](agent/tools.py) with self-contained Python functions taking `_state` as their first parameter plus `init_state(initial_state)` (in-memory state, no live API calls so Distil can execute them inside its rollout sandbox). The `distil-cli` skill can port your existing LiveKit tools into this format automatically.
2. **Update the prompt and config:** edit `task_description`, `tools`, and `llm_as_a_judge_instructions` in [`agent/job_description.json`](agent/job_description.json) and [`agent/config.yaml`](agent/config.yaml).
3. **Replace the 20 test cases:** put your test scenarios in [`agent/test_rollout_specs.jsonl`](agent/test_rollout_specs.jsonl) and re-run Steps 0–4 without changing `livekit_agent.py` or `web_app.py`.

---

## Next Steps: Closing the Remaining Edge Cases with RL

The standard recipe is a short SFT stage first so the model learns the tools and workflow, then Rollout RL to push reliability on hard edge cases. SFT reaches `85%` from `12` training conversations and still misses 3 cases:

- **Leaked masked phone digits aloud:** After the guest gave a wrong verification number `555-0199`, the model replied `"The phone number 555-0199 doesn’t match the reservation on file (***-0177)."` — exposing the masked digits from `lookup_reservation` as a hint instead of just asking for the right number.
- **Calendar slip and wrong tool call on a cancelled booking:** Asked to rebook a cancelled reservation for "this Friday," the model offered `"Friday, May 16th"` — May 16 is a Saturday — and then checked availability as if rescheduling the cancelled booking instead of checking a new table.
- **Miscounted group size and doubled down:** When asked for `"me, my partner, 4 coworkers, and 3 kids"`, which is `9` guests, the model called `check_availability` with `party_size: 10` and repeated `"your party of 10"` twice — even after the guest suggested `"a table of 5 and a table of 4"`.

We will continue from this SFT checkpoint with Distil rollout RL on harder test cases and a grounding reward to close these gaps.

---

## Manual CLI Reference

<details>
<summary>Expand exact manual CLI commands (Steps 0–4, LiveKit & Web UI)</summary>

**Prerequisites:** Python 3.11+, [`distil` CLI `>= 0.48.0`](https://app.distillabs.ai), and `pip install -r requirements.txt`. Always run `--dry-run` first to check pricing before starting a paid job. Total across Steps 0–4: `$39.77` in `~60 min` wall clock (endpoint live at `~36 min` when Steps 1 and 2 run in parallel).

### Step 0 — Run local tests

**Cost:** `$0` · **Wall clock:** `< 5s`

```bash
python3 -m unittest discover -s tests -v
```

### Step 1 — Upload `agent/` and evaluate baselines

**Cost:** `$5.53` · **Wall clock:** `~31 min`

```bash
distil dataset create --data agent/
# Save the returned ID as <BASE_DS>.

distil student-evaluation create-from-dataset <BASE_DS> --dry-run
distil student-evaluation create-from-dataset <BASE_DS>  # $0.65, ~31 min wall

# Benchmark the Kimi teacher on the same 20 cases ($4.88, ~8 min wall)
distil teacher-evaluation create-from-dataset <BASE_DS> --evaluation-type rollouts --dry-run
distil teacher-evaluation create-from-dataset <BASE_DS> --evaluation-type rollouts
```

### Step 2 — Generate synthetic training conversations

**Cost:** `$28.51` · **Wall clock:** `~13 min`

`agent/train.jsonl` ships `2` verified seed conversations covering all 4 tools, so rollout simulation expands directly on `<BASE_DS>` (`train_generation_target: 8` in [`agent/config.yaml`](agent/config.yaml)) with no smoke step or config edits needed:

```bash
distil dataset rollout-simulation-train <BASE_DS> --dry-run
distil dataset rollout-simulation-train <BASE_DS>  # $28.51, ~13 min wall
# Poll: distil dataset status <SFT_DS> — wait for JOB_SUCCESS.
```

### Step 3 — Run SFT on `Qwen3.5-4B`

**Cost:** `$0.08` · **Wall clock:** `~15 min`

```bash
distil slm create-from-dataset <SFT_DS> --training-type sft --dry-run
distil slm create-from-dataset <SFT_DS> --training-type sft
# Poll: distil slm status <SFT_SLM> — wait for JOB_SUCCESS.
```

### Step 4 — Evaluate, deploy, and run in LiveKit + Web UI

**Cost:** `$5.65` · **Wall clock:** `~7 min` to live endpoint / `~25 min` for parallel eval

Run the evaluation and deployment in parallel:

```bash
distil student-evaluation create-from-dataset <BASE_DS> --slm <SFT_SLM> --dry-run
distil deployment create-from-slm <SFT_SLM> --dry-run

distil student-evaluation create-from-dataset <BASE_DS> --slm <SFT_SLM>  # $0.65, ~25 min wall
distil deployment create-from-slm <SFT_SLM>  # $5.00, ~7 min wall
# Once <DEPLOYMENT_ID> reaches JOB_SUCCESS:

distil inference-endpoint create-from-deployment --name verbena-sft <DEPLOYMENT_ID>
distil api-keys create verbena-sft-client  # writes verbena-sft-client.json locally — keep it out of git
distil inference-endpoint link-api-key <ENDPOINT_UNIQUE_NAME> verbena-sft-client
```

Dev deployment costs `$5` and stops after `6 hours` or `1 hour` idle. After linking a new API key, wait up to a minute before sending the first request.

Talk to the deployed model in **LiveKit Agents** — text console works out of the box, or attach STT/TTS plugins in [`livekit_agent.py`](livekit_agent.py) for voice:

```bash
export RECEPTIONIST_BASE_URL=https://inference.distillabs.ai/v1
export RECEPTIONIST_API_KEY="$(python3 -c 'import json; print(json.load(open("verbena-sft-client.json"))["secret"])')"
export RECEPTIONIST_MODEL=<ENDPOINT_UNIQUE_NAME>
python3 livekit_agent.py console --text
```

Or launch the local web UI to chat and inspect the reservation book:

```bash
python3 web_app.py --port 8766
# Open http://127.0.0.1:8766
```

</details>

---

## Project Layout

```text
├── README.md                    # Quickstart, results, cost & time
├── requirements.txt             # LiveKit Agents + OpenAI client dependencies
├── agent/
│   ├── tools.py                 # 4 Python tools shared by Distil, LiveKit & web UI
│   ├── job_description.json     # Bistro Verbena prompt, 4 tool schemas, pass/fail rubric
│   ├── config.yaml              # SFT config (Qwen3.5-4B)
│   ├── train.jsonl              # 2 verified seed conversations covering all 4 tools
│   └── test_rollout_specs.jsonl # 20 test scenarios
├── livekit_agent.py             # LiveKit Agents app (text console & voice-ready)
├── web_app.py                   # Local web chat server
├── web/index.html               # Browser chat + reservation book UI
└── tests/
    ├── test_tools.py            # Tests for tools, specs, and config
    └── test_web_app.py          # Tests for web server & LiveKit runner
```
