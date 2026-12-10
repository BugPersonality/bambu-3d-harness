"""5-layer memory engine: deterministic Supersedes compiler, FTS5 search, P6 retro harvester."""

from harness.memory.design_compile import (
    DesignCompileError,
    DesignCompileResult,
    DesignLogEntry,
    compile_design_log,
    compile_design_log_text,
    extract_source_hash,
    parse_design_log,
    verify_design_active_sync,
)
from harness.memory.fts_search import MemorySearchHit, MemorySearchIndex, search_memory
from harness.memory.retro_harvest import (
    AceBulletProposal,
    CalibrationPatchProposal,
    MechanicsPatchProposal,
    PostmortemMeasurement,
    PrintPostmortemRecord,
    RetroHarvestPacket,
    harvest_retro,
)

__all__ = [
    "AceBulletProposal",
    "CalibrationPatchProposal",
    "DesignCompileError",
    "DesignCompileResult",
    "DesignLogEntry",
    "MechanicsPatchProposal",
    "MemorySearchHit",
    "MemorySearchIndex",
    "PostmortemMeasurement",
    "PrintPostmortemRecord",
    "RetroHarvestPacket",
    "compile_design_log",
    "compile_design_log_text",
    "extract_source_hash",
    "harvest_retro",
    "parse_design_log",
    "search_memory",
    "verify_design_active_sync",
]
