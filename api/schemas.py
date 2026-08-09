from pydantic import BaseModel


class CameraKeyRequest(BaseModel):
    key: str

class PersonRequest(BaseModel):
    person: str