import { useEffect, useState } from "react";
import type { FormEvent } from "react";

type HistoryEvent = {
  event_id: string;
  equipment_id: string;
  occurred_at: string;
  summary: string;
  details: string;
  recorded_by: string;
};

type MaintenanceTicket = {
  ticket_id: string;
  equipment_id: string;
  title: string;
  description: string;
  status: "pending_approval" | "open" | "rejected";
  requested_at: string;
  requested_by: string;
  approved_by?: string | null;
};

type AuditEvent = {
  event_id: string;
  entity_type: string;
  entity_id: string;
  action: string;
  actor: string;
  created_at: string;
};

async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body?.detail ?? `Erreur HTTP ${response.status}`);
  }
  return response.json() as Promise<T>;
}

function localDateTimeValue() {
  return new Date(Date.now() - new Date().getTimezoneOffset() * 60_000)
    .toISOString()
    .slice(0, 16);
}

type McpPanelProps = {
  role: "viewer" | "maintenance" | "admin";
};

function McpPanel({ role }: McpPanelProps) {
  const [equipmentId, setEquipmentId] = useState("");
  const [operator, setOperator] = useState("");
  const [history, setHistory] = useState<HistoryEvent[]>([]);
  const [openTickets, setOpenTickets] = useState<MaintenanceTicket[]>([]);
  const [pendingTickets, setPendingTickets] = useState<MaintenanceTicket[]>([]);
  const [auditEvents, setAuditEvents] = useState<AuditEvent[]>([]);
  const [occurredAt, setOccurredAt] = useState(localDateTimeValue);
  const [eventSummary, setEventSummary] = useState("");
  const [eventDetails, setEventDetails] = useState("");
  const [ticketTitle, setTicketTitle] = useState("");
  const [ticketDescription, setTicketDescription] = useState("");
  const [ticketRequestKey, setTicketRequestKey] = useState<string | null>(null);
  const [historyRequestKey, setHistoryRequestKey] = useState<string | null>(null);
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);

  async function refreshWorkflow() {
    const [pending, audit] = await Promise.all([
      role === "viewer"
        ? Promise.resolve({ items: [] as MaintenanceTicket[] })
        : api<{ items: MaintenanceTicket[] }>("/api/mcp/tickets/pending"),
      role === "admin"
        ? api<{ items: AuditEvent[] }>("/api/mcp/audit?limit=20")
        : Promise.resolve({ items: [] as AuditEvent[] }),
    ]);
    setPendingTickets(pending.items);
    setAuditEvents(audit.items);
  }

  useEffect(() => {
    void refreshWorkflow().catch((error: Error) => setNotice(error.message));
  }, []);

  async function loadEquipment(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const normalizedId = equipmentId.trim();
    if (!normalizedId) return;
    setBusy(true);
    setNotice("");
    try {
      const [historyResponse, ticketResponse] = await Promise.all([
        api<{ items: HistoryEvent[] }>(
          `/api/mcp/equipment/${encodeURIComponent(normalizedId)}/history`,
        ),
        api<{ items: MaintenanceTicket[] }>(
          `/api/mcp/equipment/${encodeURIComponent(normalizedId)}/tickets`,
        ),
      ]);
      setHistory(historyResponse.items);
      setOpenTickets(ticketResponse.items);
      await refreshWorkflow();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "La consultation MCP a échoué.");
    } finally {
      setBusy(false);
    }
  }

  async function recordHistory(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const normalizedId = equipmentId.trim();
    if (!normalizedId || !operator.trim()) {
      setNotice("Indiquez un équipement et le nom de l'opérateur.");
      return;
    }
    const idempotencyKey = historyRequestKey ?? crypto.randomUUID();
    setHistoryRequestKey(idempotencyKey);
    setBusy(true);
    setNotice("");
    try {
      await api(`/api/mcp/equipment/${encodeURIComponent(normalizedId)}/history`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          occurred_at: new Date(occurredAt).toISOString(),
          summary: eventSummary,
          details: eventDetails,
          recorded_by: operator.trim(),
          idempotency_key: idempotencyKey,
        }),
      });
      setHistoryRequestKey(null);
      setEventSummary("");
      setEventDetails("");
      await loadEquipmentFor(normalizedId);
      setNotice("Événement enregistré et journalisé.");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "L'enregistrement a échoué.");
    } finally {
      setBusy(false);
    }
  }

  async function loadEquipmentFor(id: string) {
    const [historyResponse, ticketResponse] = await Promise.all([
      api<{ items: HistoryEvent[] }>(
        `/api/mcp/equipment/${encodeURIComponent(id)}/history`,
      ),
      api<{ items: MaintenanceTicket[] }>(
        `/api/mcp/equipment/${encodeURIComponent(id)}/tickets`,
      ),
    ]);
    setHistory(historyResponse.items);
    setOpenTickets(ticketResponse.items);
    await refreshWorkflow();
  }

  async function requestTicket(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const normalizedId = equipmentId.trim();
    if (!normalizedId || !operator.trim()) {
      setNotice("Indiquez un équipement et le nom de l'opérateur.");
      return;
    }
    const idempotencyKey = ticketRequestKey ?? crypto.randomUUID();
    setTicketRequestKey(idempotencyKey);
    setBusy(true);
    setNotice("");
    try {
      const response = await api<{ ticket: MaintenanceTicket }>("/api/mcp/tickets", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          equipment_id: normalizedId,
          title: ticketTitle,
          description: ticketDescription,
          idempotency_key: idempotencyKey,
          requested_by: operator.trim(),
        }),
      });
      setTicketRequestKey(null);
      setTicketTitle("");
      setTicketDescription("");
      await refreshWorkflow();
      setNotice(
        `Demande ${response.ticket.ticket_id} créée en attente de votre approbation.`,
      );
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "La demande de ticket a échoué.");
    } finally {
      setBusy(false);
    }
  }

  async function decideTicket(
    ticket: MaintenanceTicket,
    decision: "approve" | "reject",
  ) {
    if (!operator.trim()) {
      setNotice("Indiquez votre nom avant de valider une demande.");
      return;
    }
    const action = decision === "approve" ? "approuver" : "refuser";
    if (!window.confirm(`Voulez-vous ${action} le ticket ${ticket.ticket_id} ?`)) return;

    setBusy(true);
    setNotice("");
    try {
      await api(`/api/mcp/tickets/${encodeURIComponent(ticket.ticket_id)}/${decision}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          operator: operator.trim(),
          confirmation_phrase: `${decision === "approve" ? "APPROUVER" : "REFUSER"} ${ticket.ticket_id}`,
        }),
      });
      const currentEquipmentId = equipmentId.trim();
      if (currentEquipmentId) await loadEquipmentFor(currentEquipmentId);
      else await refreshWorkflow();
      setNotice(
        decision === "approve"
          ? `Ticket ${ticket.ticket_id} confirmé et ouvert.`
          : `Demande ${ticket.ticket_id} refusée.`,
      );
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "La décision n'a pas été enregistrée.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel mcp-panel">
      <div className="section-heading">
        <div>
          <p className="eyebrow">ÉTAPE 4 · CONNECTEUR MCP</p>
          <h2>Outils de maintenance</h2>
        </div>
        <span className="step-badge mcp-badge">MCP</span>
      </div>
      <p className="panel-copy">
        Outils disponibles dans VS Code : historique équipement, tickets ouverts et
        préparation de tickets. Le connecteur utilise un stockage SQLite local de
        démonstration ; aucun CMMS externe n'est configuré.
      </p>
      {notice && <p className="mcp-notice" role="status">{notice}</p>}

      <form className="mcp-lookup" onSubmit={loadEquipment}>
        <label className="field">
          <span>Identifiant équipement</span>
          <input
            value={equipmentId}
            onChange={(event) => setEquipmentId(event.target.value)}
            placeholder="SAN-LAB-2000"
            maxLength={64}
          />
        </label>
        <label className="field">
          <span>Opérateur</span>
          <input
            value={operator}
            onChange={(event) => setOperator(event.target.value)}
            placeholder="Votre nom"
            maxLength={100}
          />
        </label>
        <button className="secondary-button" type="submit" disabled={busy || !equipmentId.trim()}>
          Consulter l'équipement
        </button>
      </form>

      <div className="mcp-columns">
        <section className="mcp-subpanel">
          <h3>Historique équipement</h3>
          {history.length === 0 ? (
            <p className="mcp-empty">Aucun événement local pour cet équipement.</p>
          ) : (
            <ul className="mcp-list">
              {history.map((event) => (
                <li key={event.event_id}>
                  <strong>{event.summary}</strong>
                  <span>{new Date(event.occurred_at).toLocaleString("fr-FR")}</span>
                  <p>{event.details}</p>
                  <small>Saisi par {event.recorded_by}</small>
                </li>
              ))}
            </ul>
          )}
          {role !== "viewer" && (
            <form
              className="mcp-form"
              onSubmit={recordHistory}
              onChange={() => setHistoryRequestKey(null)}
            >
              <h4>Ajouter un événement local</h4>
              <label className="field">
                <span>Date et heure</span>
                <input
                  type="datetime-local"
                  required
                  value={occurredAt}
                  onChange={(event) => setOccurredAt(event.target.value)}
                />
              </label>
              <label className="field">
                <span>Résumé</span>
                <input
                  required
                  maxLength={160}
                  value={eventSummary}
                  onChange={(event) => setEventSummary(event.target.value)}
                />
              </label>
              <label className="field">
                <span>Détails</span>
                <textarea
                  required
                  maxLength={2000}
                  rows={3}
                  value={eventDetails}
                  onChange={(event) => setEventDetails(event.target.value)}
                />
              </label>
              <button className="secondary-button" type="submit" disabled={busy || !operator.trim()}>
                Enregistrer l'événement
              </button>
            </form>
          )}
        </section>

        <section className="mcp-subpanel">
          <h3>Tickets ouverts</h3>
          {openTickets.length === 0 ? (
            <p className="mcp-empty">Aucun ticket ouvert pour cet équipement.</p>
          ) : (
            <ul className="mcp-list">
              {openTickets.map((ticket) => (
                <li key={ticket.ticket_id}>
                  <strong>{ticket.title}</strong>
                  <span>{ticket.ticket_id} · {new Date(ticket.requested_at).toLocaleDateString("fr-FR")}</span>
                  <p>{ticket.description}</p>
                  <small>Ouvert par {ticket.approved_by ?? ticket.requested_by}</small>
                </li>
              ))}
            </ul>
          )}
          {role !== "viewer" && (
            <form
              className="mcp-form"
              onSubmit={requestTicket}
              onChange={() => setTicketRequestKey(null)}
            >
              <h4>Préparer un ticket</h4>
              <p className="helper-text">
                La demande restera en attente : aucun ticket ne sera ouvert sans votre confirmation.
              </p>
              <label className="field">
                <span>Titre</span>
                <input
                  required
                  maxLength={160}
                  value={ticketTitle}
                  onChange={(event) => setTicketTitle(event.target.value)}
                />
              </label>
              <label className="field">
                <span>Description</span>
                <textarea
                  required
                  maxLength={2000}
                  rows={3}
                  value={ticketDescription}
                  onChange={(event) => setTicketDescription(event.target.value)}
                />
              </label>
              <button className="secondary-button" type="submit" disabled={busy || !operator.trim()}>
                Préparer pour approbation
              </button>
            </form>
          )}
        </section>
      </div>

      {role !== "viewer" && <section className="mcp-approval">
        <div className="section-heading">
          <div><p className="eyebrow">VALIDATION HUMAINE</p><h3>Demandes en attente</h3></div>
          <button
            className="text-button"
            type="button"
            disabled={busy}
            onClick={() => void refreshWorkflow().catch((error: Error) => setNotice(error.message))}
          >
            Actualiser
          </button>
        </div>
        {pendingTickets.length === 0 ? (
          <p className="mcp-empty">Aucune demande à valider.</p>
        ) : (
          <ul className="mcp-pending-list">
            {pendingTickets.map((ticket) => (
              <li key={ticket.ticket_id}>
                <div>
                  <strong>{ticket.title}</strong>
                  <p>{ticket.ticket_id} · {ticket.equipment_id} · demandé par {ticket.requested_by}</p>
                  <small>{ticket.description}</small>
                </div>
                <div className="mcp-actions">
                  <button
                    className="primary-button"
                    type="button"
                    disabled={busy || !operator.trim()}
                    onClick={() => void decideTicket(ticket, "approve")}
                  >
                    Confirmer
                  </button>
                  <button
                    className="delete-button"
                    type="button"
                    disabled={busy || !operator.trim()}
                    onClick={() => void decideTicket(ticket, "reject")}
                  >
                    Refuser
                  </button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>}

      {role === "admin" && <details className="mcp-audit">
        <summary>Journal d'audit récent ({auditEvents.length})</summary>
        {auditEvents.length === 0 ? (
          <p className="mcp-empty">Aucune action enregistrée.</p>
        ) : (
          <ul>
            {auditEvents.map((event) => (
              <li key={event.event_id}>
                <time dateTime={event.created_at}>
                  {new Date(event.created_at).toLocaleString("fr-FR")}
                </time>
                <strong>{event.action}</strong>
                <span>{event.entity_type} {event.entity_id} · {event.actor}</span>
              </li>
            ))}
          </ul>
        )}
      </details>}
    </section>
  );
}

export default McpPanel;
