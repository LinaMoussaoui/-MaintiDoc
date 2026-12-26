from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from .auth import Principal, require_role
from .config import DATA_DIR
from .maintenance import (
    IdempotencyConflict,
    MaintenanceService,
    TicketNotFound,
    TicketStateConflict,
)


router = APIRouter(prefix="/api/mcp", tags=["maintenance MCP"])
service = MaintenanceService(DATA_DIR / "maintenance.sqlite3")


class HistoryEventRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    occurred_at: datetime
    summary: str = Field(min_length=1, max_length=160)
    details: str = Field(min_length=1, max_length=2000)
    recorded_by: str = Field(min_length=1, max_length=100)
    idempotency_key: str = Field(min_length=8, max_length=128)


class TicketDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    equipment_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=160)
    description: str = Field(min_length=1, max_length=2000)
    idempotency_key: str = Field(min_length=8, max_length=128)
    requested_by: str = Field(min_length=1, max_length=100)


class TicketDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operator: str = Field(min_length=1, max_length=100)
    confirmation_phrase: str = Field(min_length=1, max_length=128)


def _validation_error(error: ValueError) -> HTTPException:
    if isinstance(error, IdempotencyConflict):
        return HTTPException(status_code=409, detail=str(error))
    if isinstance(error, TicketStateConflict):
        return HTTPException(status_code=409, detail=str(error))
    return HTTPException(status_code=422, detail=str(error))


def _require_role(request: Request, role: str) -> Principal:
    principal = request.state.principal
    require_role(principal, role)
    return principal


@router.get("/equipment/{equipment_id}/history")
def get_equipment_history(
    equipment_id: str,
    http_request: Request,
) -> dict[str, list[dict[str, Any]]]:
    _require_role(http_request, "viewer")
    try:
        return {"items": service.get_equipment_history(equipment_id)}
    except ValueError as error:
        raise _validation_error(error) from error


@router.post("/equipment/{equipment_id}/history")
def record_equipment_history(
    equipment_id: str,
    request: HistoryEventRequest,
    http_request: Request,
) -> dict[str, Any]:
    actor = _require_role(http_request, "maintenance")
    actor_name = actor.display_name
    try:
        event = service.record_equipment_history(
            equipment_id=equipment_id,
            occurred_at=request.occurred_at.isoformat(),
            summary=request.summary,
            details=request.details,
            recorded_by=actor_name,
            idempotency_key=request.idempotency_key,
        )
    except ValueError as error:
        raise _validation_error(error) from error
    return {"event": event}


@router.get("/equipment/{equipment_id}/tickets")
def get_open_tickets(
    equipment_id: str,
    http_request: Request,
) -> dict[str, list[dict[str, Any]]]:
    _require_role(http_request, "viewer")
    try:
        return {"items": service.get_open_tickets(equipment_id)}
    except ValueError as error:
        raise _validation_error(error) from error


@router.post("/tickets")
def create_ticket(request: TicketDraftRequest, http_request: Request) -> dict[str, Any]:
    actor = _require_role(http_request, "maintenance")
    actor_name = actor.display_name
    try:
        ticket = service.create_ticket(
            equipment_id=request.equipment_id,
            title=request.title,
            description=request.description,
            idempotency_key=request.idempotency_key,
            requested_by=actor_name,
        )
    except ValueError as error:
        raise _validation_error(error) from error
    return {"ticket": ticket}


@router.get("/tickets/pending")
def get_pending_tickets(request: Request) -> dict[str, list[dict[str, Any]]]:
    _require_role(request, "maintenance")
    return {"items": service.get_pending_tickets()}


@router.post("/tickets/{ticket_id}/approve")
def approve_ticket(
    ticket_id: str,
    request: TicketDecisionRequest,
    http_request: Request,
) -> dict[str, Any]:
    actor = _require_role(http_request, "maintenance")
    actor_name = actor.display_name
    try:
        ticket = service.approve_ticket(
            ticket_id=ticket_id,
            approved_by=actor_name,
            confirmation_phrase=request.confirmation_phrase,
        )
    except TicketNotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise _validation_error(error) from error
    return {"ticket": ticket}


@router.post("/tickets/{ticket_id}/reject")
def reject_ticket(
    ticket_id: str,
    request: TicketDecisionRequest,
    http_request: Request,
) -> dict[str, Any]:
    actor = _require_role(http_request, "maintenance")
    actor_name = actor.display_name
    try:
        ticket = service.reject_ticket(
            ticket_id=ticket_id,
            rejected_by=actor_name,
            confirmation_phrase=request.confirmation_phrase,
        )
    except TicketNotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise _validation_error(error) from error
    return {"ticket": ticket}


@router.get("/audit")
def get_audit_events(
    request: Request,
    limit: int = Query(default=30, ge=1, le=100),
) -> dict[str, list[dict[str, Any]]]:
    _require_role(request, "admin")
    return {"items": service.get_audit_events(limit)}
