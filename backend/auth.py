from dataclasses import dataclass

from fastapi import HTTPException


ROLE_LEVEL = {"viewer": 10, "maintenance": 20, "admin": 30}


@dataclass(frozen=True)
class Principal:
    username: str
    display_name: str
    role: str
    groups: tuple[str, ...]


def require_role(principal: Principal, required_role: str) -> None:
    if ROLE_LEVEL.get(principal.role, 0) < ROLE_LEVEL.get(required_role, 100):
        raise HTTPException(status_code=403, detail="Droits insuffisants.")
