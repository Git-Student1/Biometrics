from dataclasses import dataclass, asdict
from typing import Literal


@dataclass
class PersonEvaluationResult:
    person: str
    matches: str
    match_ratio: float
    mean_similarity: float
    max_similarity: float


@dataclass
class IdentificationResult:
    person: str

@dataclass
class VerificationResult:
    isThatPerson: bool


@dataclass
class PersonProgress:
    person: str
    total: int
    analyzed: int


PredictionMessage = (
    PersonEvaluationResult
    | IdentificationResult
    | PersonProgress
)