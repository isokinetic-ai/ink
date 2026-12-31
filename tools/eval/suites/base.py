#!/usr/bin/env python3
"""Common data models and runner interfaces for ink evaluation suites."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional


@dataclass
class HarnessRunConfig:
    """Configuration forwarded to the `ink` CLI binary for each task episode."""

    ink_bin: Path
    server_url: str
    model_name: str = "inkling-2-mini"
    lora: Optional[str] = None
    lora_scale: float = 1.0
    reasoning_effort: str = "low"
    temperature: float = 0.0
    seed: Optional[int] = None
    max_tokens: int = 4096
    context_limit: int = 32768
    max_turns: int = 24
    eval_timeout: Optional[float] = None
    max_output_chars: Optional[int] = None
    episode_timeout: float = 600.0
    allow_exec: bool = False
    container_bin: Optional[str] = None
    system_prompt_file: Optional[Path] = None
    extra_system: Optional[str] = None
    bash_image: str | None = None
    python_bridge: bool = False
    python_wasi: bool = False
    commands: bool = False
    native_files: bool = False
    swift_build: bool = False
    detect_repeats: bool = False
    helper_server: Optional[str] = None
    helper_turns: int = 3
    helper_first: Optional[int] = None
    helper_unsure: Optional[int] = None
    helper_random: Optional[float] = None
    helper_thinks: bool = False
    redirect_reads: bool = False
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    tool_temperature: float | None = None
    reasoning_rewind: bool = False
    reasoning_repeat_margin: float | None = None
    reasoning_loop_temperature: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None


@dataclass
class TaskSpec:
    """Suite-agnostic task descriptor."""

    suite: str
    task_id: str
    category: str
    prompt: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CriterionResult:
    name: str
    passed: bool
    score: float
    weight: float = 1.0
    detail: str = ""


@dataclass
class EvalRecord:
    """Complete graded episode record written to `results.jsonl`."""

    suite: str
    task_id: str
    category: str
    resolved: bool
    score: float
    reward: float
    elapsed_seconds: float
    trace_path: Optional[str] = None
    error: Optional[str] = None
    criteria: list[dict[str, Any]] = field(default_factory=list)
    harness_summary: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    transport: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


InkInvoker = Callable[
    [
        TaskSpec,
        Path,          # workspace_dir
        Path,          # trace_json_path
        Optional[str], # container_name
        Optional[str], # container_workdir
        Optional[str], # container_setup
        Optional[str], # extra_system_prompt
        bool,          # allow_exec
    ],
    tuple[int, str, str, Optional[dict[str, Any]]],
]
