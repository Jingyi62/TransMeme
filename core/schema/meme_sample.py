"""MemeSample - Input sample for transcreation pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import warnings


MAX_INPUT_IMAGE_BYTES = 50 * 1024 * 1024
MAX_INPUT_IMAGE_PIXELS = 100_000_000


def validate_image_file(path: Path, *, require_format: str | None = None) -> None:
    """Reject oversized, malformed, decompression-bomb, or wrong-format images."""
    from PIL import Image, UnidentifiedImageError

    if path.stat().st_size > MAX_INPUT_IMAGE_BYTES:
        raise ValueError("Image exceeds the 50 MiB limit")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                width, height = image.size
                if require_format and image.format != require_format:
                    raise ValueError(
                        f"Image uses {image.format or 'an unknown format'}, not {require_format}"
                    )
                image.verify()
        if width < 1 or height < 1 or width * height > MAX_INPUT_IMAGE_PIXELS:
            raise ValueError("Image dimensions are invalid or exceed 100 megapixels")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("Image exceeds Pillow's safe decompression limit") from exc
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError("File is not a readable image") from exc


def _validate_input_image(path: Path) -> None:
    """Backward-compatible input validator."""
    validate_image_file(path)


@dataclass
class MemeSample:
    """Input meme sample for cross-cultural transcreation."""

    sample_id: str
    image_path: str
    source_culture: str
    target_culture: str
    source_caption: Optional[str] = None
    ocr_text: Optional[str] = None
    text_regions: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_image(
        cls,
        image_path: str,
        source_culture: str,
        target_culture: str,
        sample_id: Optional[str] = None,
        source_caption: Optional[str] = None,
        **metadata: Any,
    ) -> "MemeSample":
        """Create MemeSample from image path."""
        path = Path(image_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Input image does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"Input image is not a file: {path}")
        _validate_input_image(path)
        source = str(source_culture or "").strip().lower()
        target = str(target_culture or "").strip().lower()
        if source not in {"zh", "en"} or target not in {"zh", "en"}:
            raise ValueError("source_culture and target_culture must be 'zh' or 'en'")
        if source == target:
            raise ValueError("source_culture and target_culture must differ")
        sid = sample_id or path.stem
        if (
            not sid
            or sid in {".", ".."}
            or "/" in sid
            or "\\" in sid
            or any(ord(char) < 32 for char in sid)
        ):
            raise ValueError(
                "sample_id must be a non-empty directory name without path separators"
            )
        return cls(
            sample_id=sid,
            image_path=str(path.resolve()),
            source_caption=source_caption,
            source_culture=source,
            target_culture=target,
            metadata=dict(metadata),
        )

    def with_ocr_text(self, ocr_text: str) -> "MemeSample":
        """Return a copy with OCR text filled; use as source_caption if empty."""
        return MemeSample(
            sample_id=self.sample_id,
            image_path=self.image_path,
            source_caption=self.source_caption or ocr_text,
            ocr_text=ocr_text,
            text_regions=list(self.text_regions),
            source_culture=self.source_culture,
            target_culture=self.target_culture,
            metadata=dict(self.metadata),
        )
