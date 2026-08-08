"""Unified configuration management for TransMeme."""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    """Central config for the transcreation pipeline."""

    # API（统一使用同一把 DashScope key）
    # DASHSCOPE_API_KEY: 文本 LLM、VLM、图片编辑
    api_key: str = field(default_factory=lambda: os.getenv("DASHSCOPE_API_KEY", ""))
    vlm_api_key: str = field(default_factory=lambda: os.getenv("DASHSCOPE_API_KEY", ""))

    # Models
    # VLM: qwen3-vl-plus（IntentionAnalyzer、多模态理解）
    # Text: qwen3-max（CulturalMapper、CriticAgent）
    vlm_model: str = field(default_factory=lambda: os.getenv("VLM_MODEL", "qwen3-vl-plus"))
    text_llm_model: str = field(default_factory=lambda: os.getenv("TEXT_LLM_MODEL", "qwen3-max"))
    judge_model: str = field(default_factory=lambda: os.getenv("JUDGE_MODEL", "qwen3-max"))
    closed_rewriter_model: str = field(
        default_factory=lambda: os.getenv("CLOSED_REWRITER_MODEL", "qwen3-max")
    )
    baseline_b1_model: str = field(
        default_factory=lambda: os.getenv("BASELINE_B1_MODEL", "qwen-image-2.0")
    )
    baseline_b2_model: str = field(
        default_factory=lambda: os.getenv("BASELINE_B2_MODEL", "qwen3-vl-plus")
    )

    # OpenAI-compatible rewriter service.
    rewriter_api_base: str = field(default_factory=lambda: os.getenv("REWRITER_API_BASE", ""))
    rewriter_api_key: str = field(default_factory=lambda: os.getenv("REWRITER_API_KEY", ""))
    rewriter_model: str = field(default_factory=lambda: os.getenv("REWRITER_MODEL", "Qwen3-8B"))
    rewriter_variant: str = field(default_factory=lambda: os.getenv("REWRITER_VARIANT", "a1").lower())
    inpaint_model_path: str = field(default_factory=lambda: os.getenv("INPAINT_MODEL_PATH", ""))
    image_edit_model: str = field(default_factory=lambda: os.getenv("IMAGE_EDIT_MODEL", "qwen-image-2.0"))

    # Paths
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    output_dir: str = field(default_factory=lambda: os.getenv("OUTPUT_DIR", ""))
    log_dir: str = field(default_factory=lambda: os.getenv("LOG_DIR", ""))

    # Logging
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # Behavior
    mock_mode: bool = field(default_factory=lambda: os.getenv("MOCK_MODE", "").lower() in ("1", "true", "yes"))
    skip_vision: bool = field(default_factory=lambda: os.getenv("SKIP_VISION", "").lower() in ("1", "true", "yes"))
    debug_mode: bool = field(default_factory=lambda: os.getenv("DEBUG_MODE", "").lower() in ("1", "true", "yes"))
    disable_critic_loop: bool = field(default_factory=lambda: os.getenv("DISABLE_CRITIC_LOOP", "").lower() in ("1", "true", "yes"))
    disable_routing: bool = field(default_factory=lambda: os.getenv("DISABLE_ROUTING", "").lower() in ("1", "true", "yes"))
    disable_cultural_planning: bool = field(default_factory=lambda: os.getenv("DISABLE_CULTURAL_PLANNING", "").lower() in ("1", "true", "yes"))
    def __post_init__(self) -> None:
        if not self.output_dir:
            self.output_dir = str(self.project_root / "outputs")
        if not self.log_dir:
            self.log_dir = str(self.project_root / "logs")


def get_config() -> Config:
    """Return singleton config."""
    return Config()
