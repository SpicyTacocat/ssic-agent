"""All settings in one place."""

from dataclasses import asdict, dataclass


@dataclass
class Settings:
    # All models can be found here: https://aistudio.google.com/docs/models
    model_id: str = "gemini-3.5-flash-lite"
    ranker_model_id: str | None = None  # None = same as model_id
    temperature: float = 0.0
    max_wait: float = 120  # seconds; a longer wait means the quota is used up
    max_attempts: int = 10
    search_limit: int = 10  # most rows one search can return
    title_first: bool = False  # search lists title, then definition, then example matches
    all_words: bool = False  # a multi-word keyword matches rows holding every word, in any field
    ssic_path: str = "data/ssic2025-cleaned.xlsx"  # relative to the repo root
    use_rules: bool = True  # False reproduces the no-rules experiments (steps 1-6)
    use_retry: bool = True  # False reproduces the no-retry experiments (steps 7-8)

    def __post_init__(self):
        if self.ranker_model_id is None:
            self.ranker_model_id = self.model_id

    def as_dict(self) -> dict:
        """Return the settings as plain values, ready to save in a run log."""
        return asdict(self)
