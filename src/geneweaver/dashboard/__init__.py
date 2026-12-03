"""GeneWeaver interactive Textual terminal dashboard package."""

from .app import GeneWeaverApp, main
from .dashboard_models import (
    CandidateRow,
    DashboardInputConfig,
    DashboardMetricsSnapshot,
    LogEntry,
    PIPELINE_STAGES,
    PipelineStatus,
    StageState,
    StageStatus,
    build_candidate_rows,
    create_initial_stages,
    map_progress_to_stages,
)
from .pipeline_worker import (
    PipelineAlreadyRunningError,
    PipelineCancelledError,
    PipelineCompletionEvent,
    PipelineProgressEvent,
    PipelineRunnerAdapter,
)
from .screens import DashboardScreen

__all__ = [
    "CandidateRow",
    "DashboardInputConfig",
    "DashboardMetricsSnapshot",
    "DashboardScreen",
    "GeneWeaverApp",
    "LogEntry",
    "PIPELINE_STAGES",
    "PipelineAlreadyRunningError",
    "PipelineCancelledError",
    "PipelineCompletionEvent",
    "PipelineProgressEvent",
    "PipelineRunnerAdapter",
    "PipelineStatus",
    "StageState",
    "StageStatus",
    "build_candidate_rows",
    "create_initial_stages",
    "main",
    "map_progress_to_stages",
]
