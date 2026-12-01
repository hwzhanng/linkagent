# LinkAgent Greenhouse RSI Architecture & Isaac Sim Handoff Guide

This document summarizes the 3-Phase ASPIRE-inspired Recursive Self-Improvement (RSI)
architecture built on `feat/rsi-skill-evolution` (branched from clean baseline `dev/core-baseline`)
and how to connect it to your Isaac Sim greenhouse simulation on the GPU workstation.

## 1. Architecture Overview

- **Model Layer (`module/agent/models/`)**
  - `OpenAIChatCompletionsModel` (`openai_chat_completions`) alongside `ark_openai_responses`,
    `ark_anthropic_messages`, and `mock`.
  - Opt-in bounded exponential backoff retries (`max_retries`, `retry_backoff_s`), opt-in loopback
    HTTP (`allow_loopback_http=True` for local vLLM/Ollama), and transport-edge multimodal
    `image_ref` PNG/JPEG keyframe encoding (no raw binary payloads in transcripts or logs).
- **Sandboxed Skill Execution & Dual-Form Hybrid Skill Library (`module/skills/sandbox/`, `module/skills/library/`)**
  - `SkillProgramValidator` + `SkillCodeSandbox`: AST whitelist (only `import math`), blocks dunders,
    `eval`/`exec`/`open`, and privileged keys (`ground_truth`, `qpos`, `sim_state`, `isaacsim`,
    `omni`, `reward`, `task_success`), with hard call-count and recursion-depth budgets.
  - `SkillLibraryStore`: persistent repository storing both:
    1. **Executable Composite Skills (`executable/*.json`, `*.py`)**: sandboxed `def run(...)`
       skills with DAG dependencies (`depends_on_skills`) that dynamically join `TopAgent`'s
       tool allowlist via `RsiGreenhouseTask`.
    2. **Playbook Guidance (`playbook/*.json`, `*.md`)**: State-Now guidance entries
       (`Trigger`, `Precondition`, `Snippet`, `Why`, `Evidence`, `Limits`); overwritten history
       moves to `changelogs/` to prevent prompt bloat.
  - `SkillLinter`: statically validates AST safety, undefined names, `run()` vs `parameters_schema`
    consistency, DAG acyclicity, unguarded seeded-search loops, seed-ID leakage, and >400-word bloat.
- **RSI Engine (`module/rsi/`)**
  - `RunArtifactRecorder` & `cluster_failures`: immutable SHA-256-manifested episode artifacts
    (`run.json`, `outcome.json`, `source/program.py`, `trace/calls.jsonl`, `media/keyframes/*.png`,
    `evaluation/oracle.json`) grouped by failure mode.
  - `audit_seed_partitions` & `seal_validation_environment`: verifies dev/unseen/heldout disjointness,
    determinism, and scene diversity; seals git commit, source tree hash, and `library_hash`.
  - `SplitEvaluator`: enforces non-privileged audit quarantine, overfitting detection (`dev - unseen`),
    and clean backend teardown on every episode.
  - Three-role governance (`ProposerRunner` → `BlindVerifierRunner` → `SkillCurator`):
    - Proposals are scrubbed of concrete seed numbers and local file paths before blind verification.
    - `WRONG` grades immediately deprecate broken skills before dispatching further work.
    - `MISLEADING` grades repair `LOUD` misfits with runnable preconditions and `SILENT` misfits by
      narrowing triggers.
    - Only `VERIFIED` + `SkillLinter`-clean skills can be promoted.
  - `CurriculumScheduler` + `CampaignOrchestrator`: dynamic prerequisite-aware task ordering with
    anti-starvation override, independent Stage-2 held-out evaluation, **Phase-3 Rerun Sweep**
    (non-destructive `rerun_02/` when `library_hash` changes), and **Phase-3 `EvoSearchEngine`**
    ($K$-candidate matrix search with `solved` / `max_iterations` / `plateau` stops).
- **Greenhouse + Sorting Workbench Seam (`module/sim/`, `proto/greenhouse.py`, `task/rsi_greenhouse/`)**
  - `MockGreenhouseBackend`: 120 plants / 1,200 tomatoes + 3-bin sorting workbench with realistic
    occlusion, force slip/bruising, silent wrong-bin sorting, step budgets, and RGB PNG keyframes.
  - `IsaacSimBridgeBackend`: isolated subprocess JSON-lines RPC client with
    `fresh_process_per_episode=True` so Omniverse/PhysX never leaks state across seeds.
  - `RsiGreenhouseTask`: dynamically converts every `PROMOTED` executable skill into a live
    `AgentTool` for `TopAgent` + injects State-Now Playbook guidance into the system prompt.

## 2. Connecting Isaac Sim on the GPU Workstation

Keep Isaac Sim dependencies (`omni`, `isaacsim`, `isaaclab`, `torch`) strictly inside an isolated
worker script outside `module/` and serve the newline-delimited JSON protocol shown in
`module/sim/isaac_worker_template.py`:

| Request `op` | Required behavior in your Isaac Sim worker |
|---|---|
| `reset` | Reset greenhouse USD stage + 1,000+ tomatoes + sorting workbench deterministically from `seed` and `task_spec`. Return non-privileged summary dict. |
| `scene_signature` | Return a deterministic SHA-256 prefix over seeded fruit poses/ripeness so `audit_seed_partitions` can prove seed diversity & reproducibility. |
| `call_primitive` | Dispatch one of the 12 public non-privileged primitives in `PUBLIC_PRIMITIVE_NAMES` (`get_task_context`, `get_robot_state`, `list_zones`, `navigate_to_zone`, `scan_zone`, `inspect_cluster`, `check_reachability`, `pick_tomato`, `navigate_to_workbench`, `inspect_workbench`, `place_in_bin`, `retract_safe`). Never return ground-truth reward or oracle flags. |
| `steps_used` | Return control ticks/steps consumed in the current episode. |
| `evaluate_oracle` | Host-only ground-truth evaluation returning `{"task_success": bool, "detail_code": str|None, "failing_primitive": str|None, ...}`. |
| `capture_keyframe` | Capture camera RGB PNG bytes and return base64 in `result_b64` (or `null`). |
| `close` | Cleanly shut down simulation stage and exit with code 0. |

## 3. Useful Commands

```bash
# Run full offline test suite (all 3 phases + architecture guardrails)
python3 -m unittest discover -s tests -v

# Run full 6-task greenhouse RSI campaign locally on the 1,200-tomato mock simulator
python3 -m script.run_rsi campaign \
  --run-root outputs/rsi_demo_run \
  --library-dir outputs/skill_library

# Run RSI campaign against your Isaac Sim worker + OpenAI-compatible VLM on GPU machine
python3 -m script.run_rsi campaign \
  --run-root outputs/isaac_campaign_01 \
  --library-dir outputs/isaac_skill_library \
  --backend isaac \
  --isaac-cmd "/path/to/isaac-python /path/to/your_isaac_greenhouse_worker.py" \
  --model-config config/openai_compatible_example.yaml \
  --model-profile openai_gpt_vision

# Lint and inspect the evolved Skill Library
python3 -m script.run_rsi lint --library-dir outputs/skill_library
python3 -m script.run_rsi inspect --library-dir outputs/skill_library
```
