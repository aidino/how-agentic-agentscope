"""Các module tiến hóa kỹ năng, tự sửa chương trình và kho lưu trữ ứng viên chống thoái hóa."""

from .candidate_archive import (
    DEFAULT_ARCHIVE_DIR,
    CandidateArchive,
    CandidateRecord,
)
from .program_evolver import (
    BUGGY_CHECKER_CODE,
    DEFAULT_PROGRAM_OUTPUT_DIR,
    REFERENCE_FIXED_CHECKER_CODE,
    build_program_repair_tools,
    create_openjudge_deepseek_model,
    evaluate_candidate_with_openjudge,
    parse_openjudge_score,
    run_checker_verification,
    validate_candidate_ast,
)
from .skill_evolver import (
    DEFAULT_REME_WORKSPACE_DIR,
    DEFAULT_SKILLS_DIR,
    build_skill_toolkit,
    create_town_agent,
    evolve_skill_from_failure,
    recall_lessons_from_reme,
    record_lesson_to_reme,
    reload_skill_loader,
)

__all__ = [
    "BUGGY_CHECKER_CODE",
    "CandidateArchive",
    "CandidateRecord",
    "DEFAULT_ARCHIVE_DIR",
    "DEFAULT_PROGRAM_OUTPUT_DIR",
    "DEFAULT_REME_WORKSPACE_DIR",
    "DEFAULT_SKILLS_DIR",
    "REFERENCE_FIXED_CHECKER_CODE",
    "build_program_repair_tools",
    "build_skill_toolkit",
    "create_openjudge_deepseek_model",
    "create_town_agent",
    "evaluate_candidate_with_openjudge",
    "evolve_skill_from_failure",
    "parse_openjudge_score",
    "recall_lessons_from_reme",
    "record_lesson_to_reme",
    "reload_skill_loader",
    "run_checker_verification",
    "validate_candidate_ast",
]
