"""ASPIRE-inspired Recursive Self-Improvement (RSI) engine for LinkAgent."""

from .artifacts import (
    FailureCluster,
    RecordedRunArtifact,
    RunArtifactRecorder,
    cluster_failures,
    sha256_bytes,
    sha256_file,
)
from .curriculum import (
    CampaignConfig,
    CampaignOrchestrator,
    CampaignReport,
    CurriculumDecision,
    CurriculumScheduler,
    TaskCampaignRecord,
)
from .evaluator import BatchEvalResult, SplitEvaluator, check_overfitting
from .evosearch import (
    DeterministicEvoCandidateGenerator,
    EvoCandidateGenerator,
    EvoCandidateResult,
    EvoIterationSummary,
    EvoSearchEngine,
    EvoSearchResult,
    LlmEvoCandidateGenerator,
)
from .loop import (
    BlindVerifierRunner,
    CurationSummary,
    ProposerRunner,
    SkillCurator,
    Stage1Result,
    sanitize_proposal_for_verifier,
)
from .provenance import (
    DirtyWorktreeError,
    SeedingAuditReport,
    audit_seed_partitions,
    seal_validation_environment,
)
from .strategy import (
    CandidateIterationOutput,
    DeterministicBlindVerifier,
    DeterministicDiagnosticProposer,
    LlmBlindVerifierStrategy,
    LlmProposerStrategy,
    ProposerStrategy,
    VerifierStrategy,
)

__all__ = [
    "BatchEvalResult",
    "BlindVerifierRunner",
    "CampaignConfig",
    "CampaignOrchestrator",
    "CampaignReport",
    "CandidateIterationOutput",
    "CurationSummary",
    "CurriculumDecision",
    "CurriculumScheduler",
    "DeterministicBlindVerifier",
    "DeterministicDiagnosticProposer",
    "DeterministicEvoCandidateGenerator",
    "DirtyWorktreeError",
    "EvoCandidateGenerator",
    "EvoCandidateResult",
    "EvoIterationSummary",
    "EvoSearchEngine",
    "EvoSearchResult",
    "FailureCluster",
    "LlmBlindVerifierStrategy",
    "LlmEvoCandidateGenerator",
    "LlmProposerStrategy",
    "ProposerRunner",
    "ProposerStrategy",
    "RecordedRunArtifact",
    "RunArtifactRecorder",
    "SeedingAuditReport",
    "SkillCurator",
    "SplitEvaluator",
    "Stage1Result",
    "TaskCampaignRecord",
    "VerifierStrategy",
    "audit_seed_partitions",
    "check_overfitting",
    "cluster_failures",
    "sanitize_proposal_for_verifier",
    "seal_validation_environment",
    "sha256_bytes",
    "sha256_file",
]
