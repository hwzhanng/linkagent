"""CLI entrypoint for running, linting, and inspecting LinkAgent RSI campaigns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys
from typing import Sequence

from module.agent import build_model
from module.rsi import (
    CampaignConfig,
    CampaignOrchestrator,
    LlmBlindVerifierStrategy,
    LlmEvoCandidateGenerator,
    LlmProposerStrategy,
)
from module.sim import (
    IsaacSimBridgeBackend,
    MockGreenhouseBackend,
    PUBLIC_PRIMITIVE_NAMES,
    build_greenhouse_task_suite,
)
from module.skills.library import SkillLibraryStore
from script.utils import load_mapping_file


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run and manage ASPIRE-inspired RSI skill-learning campaigns"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_camp = sub.add_parser("campaign", help="Run a 3-Phase RSI skill-discovery campaign")
    p_camp.add_argument("--run-root", type=Path, required=True)
    p_camp.add_argument("--library-dir", type=Path, required=True)
    p_camp.add_argument(
        "--backend",
        choices=("mock", "isaac"),
        default="mock",
        help="Simulation backend: offline mock greenhouse or Isaac Sim RPC worker",
    )
    p_camp.add_argument(
        "--isaac-cmd",
        type=str,
        default="",
        help="Command line for Isaac Sim worker when --backend isaac",
    )
    p_camp.add_argument(
        "--model-config",
        type=Path,
        default=None,
        help="Optional model profile JSON/YAML for LLM-backed Proposer/Verifier/EvoSearch",
    )
    p_camp.add_argument(
        "--model-profile",
        type=str,
        default="",
        help="Profile key inside --model-config",
    )
    p_camp.add_argument(
        "--tasks",
        type=str,
        default="",
        help="Comma-separated greenhouse task IDs (defaults to full 6-task suite)",
    )
    p_camp.add_argument("--no-rerun", action="store_true")
    p_camp.add_argument("--no-evosearch", action="store_true")
    p_camp.add_argument("--require-clean-git", action="store_true")

    p_lint = sub.add_parser("lint", help="Run static SkillLinter on a Skill Library")
    p_lint.add_argument("--library-dir", type=Path, required=True)

    p_insp = sub.add_parser("inspect", help="Print Skill Library summary and hash")
    p_insp.add_argument("--library-dir", type=Path, required=True)

    args = parser.parse_args(argv)

    if args.command == "lint":
        return _cmd_lint(args.library_dir)
    if args.command == "inspect":
        return _cmd_inspect(args.library_dir)
    return _cmd_campaign(args)


def _cmd_lint(library_dir: Path) -> int:
    store = SkillLibraryStore(library_dir, allowed_primitives=PUBLIC_PRIMITIVE_NAMES)
    reports = store.lint_all()
    payload = {name: rep.as_dict() for name, rep in reports.items()}
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    all_ok = all(rep.passed for rep in reports.values())
    return 0 if all_ok else 1


def _cmd_inspect(library_dir: Path) -> int:
    store = SkillLibraryStore(library_dir, allowed_primitives=PUBLIC_PRIMITIVE_NAMES)
    summary = {
        "library_root": str(store.root),
        "library_hash": store.library_hash,
        "promoted_executable_skills": [
            {
                "skill_id": s.skill_id,
                "version": s.version,
                "depends_on": list(s.depends_on_skills),
                "grades": dict(s.grade_counts),
                "trigger": s.trigger,
            }
            for s in store.list_promoted_executables()
        ],
        "promoted_playbook_entries": [
            {
                "entry_id": p.entry_id,
                "topic": p.topic,
                "version": p.version,
                "word_count": p.prose_word_count,
                "grades": dict(p.grade_counts),
            }
            for p in store.list_promoted_playbooks()
        ],
    }
    sys.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return 0


def _cmd_campaign(args: argparse.Namespace) -> int:
    suite = build_greenhouse_task_suite()
    if args.tasks.strip():
        wanted = {t.strip() for t in args.tasks.split(",") if t.strip()}
        tasks = tuple(t for t in suite if t.task_id in wanted)
        if not tasks:
            sys.stderr.write(f"ERROR: no tasks matched {sorted(wanted)}\n")
            return 1
    else:
        tasks = suite

    if args.backend == "mock":
        backend_factory = MockGreenhouseBackend
    else:
        if not args.isaac_cmd.strip():
            sys.stderr.write("ERROR: --isaac-cmd is required when --backend=isaac\n")
            return 1
        cmd = shlex.split(args.isaac_cmd)
        backend_factory = lambda: IsaacSimBridgeBackend(  # noqa: E731
            cmd,
            fresh_process_per_episode=True,
        )

    proposer_strategy = None
    verifier_strategy = None
    evo_generator = None
    if args.model_config is not None:
        profiles = load_mapping_file(args.model_config)
        if not args.model_profile or args.model_profile not in profiles:
            sys.stderr.write("ERROR: specify a valid --model-profile present in --model-config\n")
            return 1
        model_cfg = profiles[args.model_profile]
        proposer_strategy = LlmProposerStrategy(
            build_model(model_cfg),
            allowed_primitives=sorted(PUBLIC_PRIMITIVE_NAMES),
        )
        verifier_strategy = LlmBlindVerifierStrategy(
            build_model(model_cfg),
            allowed_primitives=sorted(PUBLIC_PRIMITIVE_NAMES),
        )
        evo_generator = LlmEvoCandidateGenerator(
            build_model(model_cfg),
            allowed_primitives=sorted(PUBLIC_PRIMITIVE_NAMES),
        )

    store = SkillLibraryStore(args.library_dir, allowed_primitives=PUBLIC_PRIMITIVE_NAMES)
    cfg = CampaignConfig(
        enable_rerun_sweep=not args.no_rerun,
        enable_evosearch=not args.no_evosearch,
        require_clean_git_for_seal=bool(args.require_clean_git),
    )
    orch = CampaignOrchestrator(
        run_root=args.run_root,
        library_store=store,
        backend_factory=backend_factory,
        config=cfg,
        proposer_strategy=proposer_strategy,
        verifier_strategy=verifier_strategy,
        evo_generator=evo_generator,
        repo_root=Path(__file__).resolve().parents[1],
    )
    report = orch.run_campaign(tasks)
    sys.stdout.write(json.dumps(report.as_dict(), indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
