from dataclasses import dataclass, asdict

@dataclass
class Segment:
    start: float            # seconds
    end: float
    source_text: str = ""
    english_text: str = ""

    def to_dict(self):
        return asdict(self)
