from typing import Annotated

from pydantic import BaseModel, StringConstraints


class LoginRequest(BaseModel):
    username: Annotated[str, StringConstraints(max_length=80)]
    password: Annotated[str, StringConstraints(max_length=256)]


class CreateKeyRequest(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
