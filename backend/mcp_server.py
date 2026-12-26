from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from .config import DATA_DIR
from .maintenance import MaintenanceService


def create_mcp_server(service: MaintenanceService) -> FastMCP:
    server = FastMCP(
        "MaintiDoc Maintenance",
        instructions=(
            "Consultation d'historique et de tickets dans le stockage local MaintiDoc. "
            "create_ticket ne fait qu'enregistrer une demande en attente : "
            "un opérateur doit l'approuver dans l'interface MaintiDoc."
        ),
    )

    @server.tool(
        description="Retourne l'historique local connu pour un équipement.",
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def get_equipment_history(equipment_id: str) -> list[dict[str, Any]]:
        return service.get_equipment_history(equipment_id)

    @server.tool(
        description="Liste les tickets ouverts, éventuellement filtrés par équipement.",
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def get_open_tickets(equipment_id: str | None = None) -> list[dict[str, Any]]:
        return service.get_open_tickets(equipment_id)

    @server.tool(
        description=(
            "Prépare une demande de ticket en attente d'approbation humaine. "
            "Ne crée jamais de ticket ouvert; un opérateur doit confirmer dans "
            "l'interface MaintiDoc. Réutiliser la même clé pour rendre les reprises idempotentes."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def create_ticket(
        equipment_id: str,
        title: str,
        description: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        ticket = service.create_ticket(
            equipment_id=equipment_id,
            title=title,
            description=description,
            idempotency_key=idempotency_key,
            requested_by="MCP",
        )
        return {
            "ticket_id": ticket["ticket_id"],
            "equipment_id": ticket["equipment_id"],
            "status": ticket["status"],
            "approval_required": True,
            "replayed": ticket["replayed"],
        }

    return server


def main() -> None:
    service = MaintenanceService(DATA_DIR / "maintenance.sqlite3")
    create_mcp_server(service).run(transport="stdio")


if __name__ == "__main__":
    main()
