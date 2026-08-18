from typing import Literal

from pydantic import BaseModel


class CameraKeyRequest(BaseModel):
    key: str

class PersonRequest(BaseModel):
    person: str


class PersonEvaluationResponse(BaseModel):
    type: Literal["person_eval"] = "person_eval"
    person: str
    matches: str
    match_ratio: float
    mean_similarity: float
    max_similarity: float


class IdentificationResultResponse(BaseModel):
    type: Literal["result"] = "result"
    person: str


class VerificationResultResponse(BaseModel):
    type: Literal["result"] = "result"
    isThatPerson: bool



class PersonProgressResponse(BaseModel):
    type: Literal["progress"] = "person_progress"
    person: str
    total: int;
    analysed: int;