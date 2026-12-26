import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import McpPanel from "./McpPanel";

type SearchResult = {
  id: string;
  citation: {
    filename: string;
    page: number;
    file_url: string;
    page_url?: string;
    crop_url?: string;
  };
};

type AgentResponse = {
  status: "answered" | "clarification";
  answer: string;
  clarification_question: string;
  strategy: string;
  retrieval_attempts: number;
  image_search: boolean;
  image_ocr_text: string;
  results: SearchResult[];
};

type ChatMessage = {
  role: "assistant" | "user";
  text: string;
  response?: AgentResponse;
  sourceFocus?: string;
};

type HistoryItem = {
  id: string;
  title: string;
  time: string;
  createdAt?: string;
  messages: ChatMessage[];
};

type SystemHealth = {
  status: string;
  storage: string;
  collections: { text: number; visual: number };
  ollama_available: boolean;
  agent_model: string;
  agent_model_available: boolean;
  vision_model: string;
  vision_model_available: boolean;
  embedding_model: string;
  reranker_model: string;
  ocr_available: boolean;
};

type IndexedDocument = {
  document_id: string;
  filename: string;
  revision: number;
  equipment_type: string;
  page_count: number;
  text_chunks: number;
  visual_items: number;
  updated_at: string;
};

type EvaluationCase = {
  id: string;
  hit: boolean;
  citation_present: boolean;
  text_present: boolean;
  expected_rank: number | null;
};

type EvaluationReport = {
  case_count: number;
  hit_at_10: number;
  recall_at_5: number;
  ndcg_at_5: number;
  mrr_at_10: number;
  citation_accuracy: number;
  text_accuracy: number;
  cases: EvaluationCase[];
};

type View = "dashboard" | "chat" | "documents" | "maintenance" | "evaluation";

const LOCAL_ROLE = "admin" as const;
const NAV_ITEMS: Array<{ id: View; label: string; icon: string }> = [
  { id: "dashboard", label: "Vue d’ensemble", icon: "▦" },
  { id: "chat", label: "Assistant RAG", icon: "✦" },
  { id: "documents", label: "Documents", icon: "▤" },
  { id: "maintenance", label: "Maintenance", icon: "⚒" },
  { id: "evaluation", label: "Évaluation", icon: "◷" },
];

function formatPercent(value: number): string {
  return new Intl.NumberFormat("fr-FR", {
    style: "percent",
    maximumFractionDigits: 0,
  }).format(value);
}

function getHistoryGroup(createdAt?: string): string {
  if (!createdAt) return "Passé";
  const date = new Date(createdAt);
  if (Number.isNaN(date.getTime())) return "Passé";

  const today = new Date();
  const targetDay = Date.UTC(date.getFullYear(), date.getMonth(), date.getDate());
  const todayDay = Date.UTC(today.getFullYear(), today.getMonth(), today.getDate());
  const daysAgo = Math.floor((todayDay - targetDay) / 86_400_000);
  if (daysAgo === 0) return "Aujourd'hui";
  if (daysAgo === 1) return "Hier";
  const todayWeek = todayDay - ((today.getDay() + 6) % 7) * 86_400_000;
  const targetWeek = targetDay - ((date.getDay() + 6) % 7) * 86_400_000;
  if (targetWeek === todayWeek) return "Cette semaine";
  if (targetWeek === todayWeek - 7 * 86_400_000) return "La semaine dernière";
  if (targetWeek < todayWeek - 7 * 86_400_000) return "Plus ancien";
  return "À venir";
}

async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body?.detail ?? `Erreur HTTP ${response.status}`);
  }
  return response.json() as Promise<T>;
}

function sourceImageUrl(
  citation: SearchResult["citation"],
  focus: string,
): string | undefined {
  const imageUrl = citation.crop_url ?? citation.page_url;
  if (!imageUrl || !citation.crop_url || !focus) return imageUrl;
  const separator = imageUrl.includes("?") ? "&" : "?";
  return `${imageUrl}${separator}focus=${encodeURIComponent(focus.slice(0, 500))}`;
}

function App() {
  const [view, setView] = useState<View>("dashboard");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [messageDraft, setMessageDraft] = useState("");
  const [history, setHistory] = useState<HistoryItem[]>(() => {
    try {
      const saved = localStorage.getItem("maintidoc-conversations");
      return saved ? JSON.parse(saved) as HistoryItem[] : [];
    } catch {
      return [];
    }
  });
  const [activeHistoryId, setActiveHistoryId] = useState("");
  const [historyMenuId, setHistoryMenuId] = useState("");
  const [pendingQuestion, setPendingQuestion] = useState("");
  const [queryImage, setQueryImage] = useState<File | null>(null);
  const [modality, setModality] = useState<"text" | "visual" | "hybrid">("hybrid");
  const [busy, setBusy] = useState(false);
  const [listening, setListening] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [notice, setNotice] = useState("");
  const [previewImage, setPreviewImage] = useState("");
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [documents, setDocuments] = useState<IndexedDocument[]>([]);
  const [workspaceBusy, setWorkspaceBusy] = useState(false);
  const [workspaceError, setWorkspaceError] = useState("");
  const [documentAction, setDocumentAction] = useState("");
  const [evaluation, setEvaluation] = useState<EvaluationReport | null>(null);
  const [evaluationBusy, setEvaluationBusy] = useState(false);
  const [evaluationError, setEvaluationError] = useState("");
  const chatEndRef = useRef<HTMLDivElement>(null);
  const documentInputRef = useRef<HTMLInputElement>(null);
  const photoInputRef = useRef<HTMLInputElement>(null);
  const recognitionRef = useRef<{
    lang: string;
    continuous: boolean;
    interimResults: boolean;
    start: () => void;
    stop: () => void;
    onresult: ((event: {
      resultIndex: number;
      results: ArrayLike<{
        0: { transcript: string };
        isFinal: boolean;
        length: number;
      }>;
    }) => void) | null;
    onstart: (() => void) | null;
    onend: (() => void) | null;
    onerror: ((event: { error: string }) => void) | null;
  } | null>(null);
  const dictatedTextRef = useRef("");
  const latestTranscriptRef = useRef("");
  const stopDictationRef = useRef(false);
  const normalizedSearch = searchQuery.trim().toLocaleLowerCase("fr-FR");
  const matchingHistory = history.filter((item) => {
    if (!normalizedSearch) return true;
    const content = [
      item.title,
      ...(item.messages ?? []).map((message) => message.text),
    ].join("\n").toLocaleLowerCase("fr-FR");
    return content.includes(normalizedSearch);
  });
  const historyGroups = matchingHistory.reduce<Record<string, HistoryItem[]>>(
    (groups, item) => {
      const label = getHistoryGroup(item.createdAt);
      (groups[label] ??= []).push(item);
      return groups;
    },
    {},
  );

  const refreshWorkspace = useCallback(async () => {
    setWorkspaceBusy(true);
    setWorkspaceError("");
    try {
      const [status, documentList] = await Promise.all([
        api<SystemHealth>("/api/health"),
        api<{ items: IndexedDocument[] }>("/api/documents"),
      ]);
      setHealth(status);
      setDocuments(documentList.items);
    } catch (error) {
      setWorkspaceError(
        error instanceof Error ? error.message : "Impossible de charger l’état du projet.",
      );
    } finally {
      setWorkspaceBusy(false);
    }
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  useEffect(() => {
    void refreshWorkspace();
  }, [refreshWorkspace]);

  useEffect(() => {
    localStorage.setItem("maintidoc-conversations", JSON.stringify(history));
  }, [history]);

  useEffect(() => {
    if (!activeHistoryId || messages.length === 0) return;
    setHistory((current) =>
      current.map((item) =>
        item.id === activeHistoryId
          ? { ...item, messages }
          : item
      )
    );
  }, [activeHistoryId, messages]);

  useEffect(() => {
    if (!previewImage) return;
    function closeOnEscape(event: KeyboardEvent) {
      if (event.key === "Escape") setPreviewImage("");
    }
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [previewImage]);

  function newDiscussion() {
    setMessages([]);
    setHistory((current) => current.map((item) => ({ ...item })));
    setActiveHistoryId("");
    setPendingQuestion("");
    setMessageDraft("");
    setQueryImage(null);
    setView("chat");
  }

  async function removeDocument(document: IndexedDocument) {
    if (!window.confirm(`Supprimer le document « ${document.filename} » (révision ${document.revision}) et ses index ?`)) {
      return;
    }
    setDocumentAction(document.document_id);
    setWorkspaceError("");
    try {
      await api(`/api/documents/${encodeURIComponent(document.document_id)}`, {
        method: "DELETE",
      });
      await refreshWorkspace();
      setNotice(`${document.filename} et ses index ont été supprimés.`);
    } catch (error) {
      setWorkspaceError(
        error instanceof Error ? error.message : "La suppression du document a échoué.",
      );
    } finally {
      setDocumentAction("");
    }
  }

  async function runEvaluation() {
    setEvaluationBusy(true);
    setEvaluationError("");
    try {
      setEvaluation(
        await api<EvaluationReport>("/api/evaluation", { method: "POST" }),
      );
    } catch (error) {
      setEvaluationError(
        error instanceof Error ? error.message : "L'évaluation a échoué.",
      );
    } finally {
      setEvaluationBusy(false);
    }
  }

  async function ask(event?: FormEvent<HTMLFormElement>, preset?: string) {
    event?.preventDefault();
    const text = (preset ?? messageDraft).trim();
    if (text.length < 2 && !queryImage) return;

    setView("chat");
    setBusy(true);
    setNotice("");
    setMessages((current) => [
      ...current,
      { role: "user", text: text || "Que montre cette photo ?" },
    ]);

    try {
      const form = new FormData();
      form.append("q", pendingQuestion || text);
      if (pendingQuestion) form.append("clarification", text);
      if (queryImage) form.append("image", queryImage);
      const response = await api<AgentResponse>(`/api/agent/ask?modality=${modality}`, {
        method: "POST",
        body: form,
      });
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          text: response.status === "answered"
            ? response.answer
            : response.clarification_question,
          response,
          sourceFocus: response.status === "answered"
            ? response.answer
            : response.clarification_question,
        },
      ]);

      const title = (text || "Analyse d'image").slice(0, 32);
      const createdAt = new Date().toISOString();
      setHistory((current) => {
        const existingId = activeHistoryId;
        if (existingId) {
          return current.map((item) =>
            item.id === existingId ? { ...item, title } : item
          );
        }
        const id = crypto.randomUUID();
        setActiveHistoryId(id);
        return [{
          id,
          title,
          createdAt,
          time: new Date().toLocaleTimeString("fr-FR", {
            hour: "2-digit",
            minute: "2-digit",
          }),
          messages: [],
        }, ...current];
      });
      setPendingQuestion(
        response.status === "clarification"
          ? pendingQuestion || [text, response.image_ocr_text].filter(Boolean).join("\n")
          : "",
      );
      setMessageDraft("");
      setQueryImage(null);
    } catch (error) {
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          text: error instanceof Error
            ? `Je ne peux pas répondre pour le moment : ${error.message}`
            : "Une erreur est survenue.",
        },
      ]);
    } finally {
      setBusy(false);
    }
  }

  async function uploadDocument(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const file = documentInputRef.current?.files?.[0];
    if (!file) return;
    setBusy(true);
    setNotice("");
    const form = new FormData();
    form.append("file", file);
    form.append("document_id", file.name.replace(/\.pdf$/i, "").toLowerCase());
    form.append("equipment_type", "SAN");
    form.append("access_groups", "maintenance");
    try {
      await api<{ document: unknown }>("/api/documents", {
        method: "POST",
        body: form,
      });
      await refreshWorkspace();
      setView("documents");
      setNotice(`${file.name} a été indexé.`);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "L'indexation a échoué.");
    } finally {
      setBusy(false);
    }
  }

  async function startListening() {
    if (recognitionRef.current) {
      stopDictationRef.current = true;
      recognitionRef.current.stop();
      return;
    }

    type Recognition = {
      lang: string;
      continuous: boolean;
      interimResults: boolean;
      start: () => void;
      stop: () => void;
      onresult: ((event: {
        resultIndex: number;
        results: ArrayLike<{
          0: { transcript: string };
          isFinal: boolean;
          length: number;
        }>;
      }) => void) | null;
      onstart: (() => void) | null;
      onend: (() => void) | null;
      onerror: ((event: { error: string }) => void) | null;
    };
    type RecognitionConstructor = new () => Recognition;
    const browserWindow = window as typeof window & {
      SpeechRecognition?: RecognitionConstructor;
      webkitSpeechRecognition?: RecognitionConstructor;
    };
    const Recognition = browserWindow.SpeechRecognition ?? browserWindow.webkitSpeechRecognition;
    if (!Recognition) {
      setNotice("La dictée vocale nécessite Google Chrome ou Microsoft Edge à jour.");
      return;
    }

    const recognition = new Recognition();
    recognitionRef.current = recognition;
    dictatedTextRef.current = "";
    latestTranscriptRef.current = "";
    stopDictationRef.current = false;
    recognition.lang = "fr-FR";
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.onresult = (event) => {
      const finalParts: string[] = [];
      const interimParts: string[] = [];
      for (let index = 0; index < event.results.length; index += 1) {
        const result = event.results[index];
        const transcript = result[0]?.transcript?.trim() ?? "";
        if (result.isFinal && transcript) {
          finalParts.push(transcript);
        } else if (!result.isFinal) {
          interimParts.push(transcript);
        }
      }
      dictatedTextRef.current = finalParts.join(" ").trim();
      const visibleText = [...finalParts, ...interimParts].join(" ").trim();
      if (visibleText) {
        latestTranscriptRef.current = visibleText;
        setMessageDraft(visibleText);
      }
    };
    recognition.onstart = () => {
      setNotice("");
      setListening(true);
    };
    recognition.onend = () => {
      if (!stopDictationRef.current && recognitionRef.current) {
        try {
          recognition.start();
          return;
        } catch {
          // The recognition session is stopped below if restart is denied.
        }
      }
      recognitionRef.current = null;
      setListening(false);
      const finalText = latestTranscriptRef.current.trim() || dictatedTextRef.current.trim();
      if (finalText) {
        setMessageDraft(finalText);
      } else if (!stopDictationRef.current) {
        setNotice("Aucune transcription reçue. Vérifiez le microphone et réessayez.");
      }
    };
    recognition.onerror = (event) => {
      if (event.error === "no-speech") {
        setNotice("Aucune voix détectée. Parlez près du microphone puis réessayez.");
      } else {
        const messages: Record<string, string> = {
          "not-allowed": "Autorisez l'accès au microphone dans Chrome ou Edge.",
          "audio-capture": "Aucun microphone utilisable n'a été détecté.",
          "network": "La reconnaissance vocale nécessite une connexion réseau.",
        };
        setNotice(messages[event.error] ?? `Erreur du microphone : ${event.error}.`);
      }
      stopDictationRef.current = true;
      recognition.stop();
    };
    try {
      recognition.start();
    } catch (error) {
      recognitionRef.current = null;
      setListening(false);
      setNotice(
        error instanceof Error
          ? `Impossible de démarrer la dictée : ${error.message}`
          : "Impossible de démarrer la dictée vocale.",
      );
    }
  }

  function speakLastResponse() {
    if (!("speechSynthesis" in window)) {
      setNotice("La lecture vocale n'est pas disponible dans ce navigateur.");
      return;
    }
    if (speaking) {
      window.speechSynthesis.cancel();
      setSpeaking(false);
      return;
    }
    const lastAssistant = [...messages].reverse().find(
      (message) => message.role === "assistant",
    );
    if (!lastAssistant) {
      setNotice("Posez une question pour que MaintiDoc lise une réponse.");
      return;
    }
    const text = lastAssistant.text
      .replace(/\s*\[[^\]]+\]\s*/g, " ")
      .replace(/<[^>]+>/g, "")
      .trim();
    if (!text) return;

    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "fr-FR";
    utterance.rate = 0.92;
    utterance.pitch = 0.9;
    const voices = window.speechSynthesis.getVoices();
    const frenchVoices = voices.filter((voice) =>
      voice.lang.toLowerCase().startsWith("fr")
    );
    const maleVoice = frenchVoices.find((voice) =>
      /paul|henri|antoine|thomas|marc|claude|male|masculin/i.test(voice.name)
    );
    const frenchVoice = maleVoice ?? frenchVoices[0];
    if (frenchVoice) utterance.voice = frenchVoice;
    if (!maleVoice) utterance.pitch = 0.78;
    utterance.onend = () => setSpeaking(false);
    utterance.onerror = () => setSpeaking(false);
    setSpeaking(true);
    window.speechSynthesis.speak(utterance);
  }

  function chooseHistory(item: HistoryItem) {
    setActiveHistoryId(item.id);
    setMessages(item.messages ?? []);
    setHistoryMenuId("");
    setView("chat");
  }

  function deleteHistory(item: HistoryItem) {
    if (!window.confirm(`Supprimer définitivement "${item.title}" ?`)) return;
    setHistory((current) => current.filter((historyItem) => historyItem.id !== item.id));
    if (activeHistoryId === item.id) {
      setActiveHistoryId("");
      setMessages([]);
      setPendingQuestion("");
    }
    setHistoryMenuId("");
  }

  return (
    <main className={`maintidoc-shell ${view === "dashboard" ? "is-dashboard" : ""}`}>
      <aside className="left-sidebar">
        <button className="maintidoc-brand" type="button" onClick={() => setView("dashboard")} aria-label="MaintiDoc accueil">
          <span className="brand-symbol">⚙</span>
          <span>Mainti<span>Doc</span></span>
          <i />
        </button>
        <label className="search-sidebar">
          <span className="search-icon">⌕</span>
          <input
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            placeholder="Rechercher une conversation..."
            aria-label="Rechercher dans l'historique"
          />
          <button type="button" onClick={() => setModality((current) => current === "hybrid" ? "text" : "hybrid")} aria-label="Changer le mode de recherche">≡</button>
        </label>

        <nav className="primary-navigation" aria-label="Navigation principale">
          {NAV_ITEMS.map((item) => (
            <button
              type="button"
              className={`navigation-item ${view === item.id ? "active" : ""}`}
              aria-current={view === item.id ? "page" : undefined}
              key={item.id}
              onClick={() => setView(item.id)}
            >
              <span aria-hidden="true">{item.icon}</span>
              {item.label}
            </button>
          ))}
        </nav>

        <button className="new-discussion" type="button" onClick={newDiscussion}>
          <span>＋</span>
          Nouvelle discussion
        </button>

        <div className="history-area">
          <h2><span>◷</span> Historique récents</h2>
          {history.length === 0 ? (
            <p className="empty-history">Aucune conversation pour le moment</p>
          ) : Object.keys(historyGroups).length === 0 ? (
            <p className="empty-history">Aucun résultat dans l'historique</p>
          ) : (
            <>
              {Object.entries(historyGroups).map(([group, items]) => (
                <section key={group}>
                  <p className="history-group">{group}</p>
                  {items.map((item) => (
                    <div className={`history-row ${activeHistoryId === item.id ? "active" : ""}`} key={item.id}>
                      <button
                        type="button"
                        className="history-item"
                        onClick={() => chooseHistory(item)}
                      >
                        <span>▰</span>
                        <strong>{item.title}</strong>
                        <small>
                          {item.createdAt
                            ? new Date(item.createdAt).toLocaleTimeString("fr-FR", {
                                hour: "2-digit",
                                minute: "2-digit",
                              })
                            : item.time}
                        </small>
                      </button>
                      <button
                        type="button"
                        className="history-menu-button"
                        aria-label={`Options pour ${item.title}`}
                        onClick={() => setHistoryMenuId((current) => current === item.id ? "" : item.id)}
                      >
                        ⋮
                      </button>
                      {historyMenuId === item.id && (
                        <div className="history-menu">
                          <button type="button" onClick={() => deleteHistory(item)}>Supprimer définitivement</button>
                        </div>
                      )}
                    </div>
                  ))}
                </section>
              ))}
            </>
          )}
        </div>

      </aside>

      {view === "dashboard" && (
        <section className="dashboard-view">
          <header className="dashboard-header">
            <div>
              <p className="dashboard-eyebrow">MAINTENANCE INTELLIGENTE · SAN</p>
              <h1>Vue d’ensemble</h1>
              <p>Votre espace de travail documentaire et d’assistance technique.</p>
            </div>
            <span className="local-status"><i /> Application locale</span>
          </header>

          {workspaceError && <p className="workspace-alert" role="alert">{workspaceError}</p>}

          <section className="dashboard-hero">
            <div className="hero-copy">
              <span className="hero-kicker">ASSISTANT DOCUMENTAIRE MULTIMODAL</span>
              <h2>Des réponses de maintenance appuyées par vos documents.</h2>
              <p>
                Interrogez les manuels, ajoutez une photo ou consultez les informations
                de maintenance. Chaque réponse documentée renvoie à sa source.
              </p>
              <div className="hero-actions">
                <button type="button" className="primary-action" onClick={() => setView("chat")}>
                  Poser une question <span aria-hidden="true">→</span>
                </button>
                <button type="button" className="secondary-action" onClick={() => setView("documents")}>
                  Gérer les documents
                </button>
              </div>
            </div>
            <img
              className="dashboard-avatar"
              src="/Avatar.png"
              alt="Portrait humain de l’assistante MaintiDoc"
            />
          </section>

          <section className="dashboard-metrics" aria-label="Indicateurs du projet">
            <article className="metric-card">
              <span className="metric-icon">▤</span>
              <div><strong>{workspaceBusy && !health ? "…" : documents.length}</strong><span>Documents indexés</span></div>
              <small>{documents.reduce((sum, document) => sum + document.page_count, 0)} pages</small>
            </article>
            <article className="metric-card">
              <span className="metric-icon">≡</span>
              <div><strong>{health?.collections.text ?? "—"}</strong><span>Passages textuels</span></div>
              <small>Index Qdrant</small>
            </article>
            <article className="metric-card">
              <span className="metric-icon">▧</span>
              <div><strong>{health?.collections.visual ?? "—"}</strong><span>Pages visuelles</span></div>
              <small>Recherche CLIP</small>
            </article>
            <article className="metric-card">
              <span className="metric-icon">◉</span>
              <div><strong>{health?.ollama_available && health.agent_model_available ? "Prêt" : "À vérifier"}</strong><span>Agent local</span></div>
              <small>{health?.agent_model ?? "Ollama"}</small>
            </article>
          </section>

          <section className="dashboard-content">
            <div className="dashboard-main-column">
              <article className="dashboard-card">
                <div className="card-heading">
                  <div><p className="dashboard-eyebrow">VOTRE BIBLIOTHÈQUE</p><h2>Documents récents</h2></div>
                  <button type="button" className="text-action" onClick={() => setView("documents")}>Tout afficher <span>→</span></button>
                </div>
                {documents.length === 0 ? (
                  <div className="empty-library">
                    <span>▤</span>
                    <p>Aucun document indexé pour l’instant.</p>
                    <button type="button" className="text-action" onClick={() => setView("documents")}>Ajouter un manuel PDF</button>
                  </div>
                ) : (
                  <div className="recent-documents">
                    {documents.slice(0, 3).map((document) => (
                      <article className="recent-document" key={document.document_id}>
                        <span className="pdf-mark">PDF</span>
                        <div><strong>{document.filename}</strong><span>{document.equipment_type} · {document.page_count} pages · révision {document.revision}</span></div>
                        <span className="document-state">Indexé</span>
                      </article>
                    ))}
                  </div>
                )}
              </article>

              <article className="dashboard-card roadmap-card">
                <div className="card-heading">
                  <div><p className="dashboard-eyebrow">FONCTIONS DU PROJET</p><h2>Un parcours de maintenance intégré</h2></div>
                </div>
                <div className="module-grid">
                  <button type="button" className="module-card" onClick={() => setView("chat")}>
                    <span>01</span><strong>Assistant RAG</strong><small>Questions, clarification et réponses sourcées</small>
                  </button>
                  <button type="button" className="module-card" onClick={() => setView("documents")}>
                    <span>02</span><strong>Recherche multimodale</strong><small>Texte, tableaux, OCR et pages visuelles</small>
                  </button>
                  <button type="button" className="module-card" onClick={() => setView("maintenance")}>
                    <span>03</span><strong>Outils de maintenance</strong><small>Historique, tickets et validation humaine</small>
                  </button>
                  <button type="button" className="module-card" onClick={() => setView("evaluation")}>
                    <span>04</span><strong>Évaluation RAG</strong><small>Mesurer le rappel, le classement et les citations</small>
                  </button>
                </div>
              </article>
            </div>

            <aside className="dashboard-side-column">
              <article className="dashboard-card service-card">
                <div className="card-heading">
                  <div><p className="dashboard-eyebrow">ÉTAT DES SERVICES</p><h2>Diagnostic local</h2></div>
                  <button type="button" className="icon-action" aria-label="Actualiser l’état du projet" onClick={() => void refreshWorkspace()}>↻</button>
                </div>
                <div className="service-row">
                  <span><i className={health?.storage === "qdrant-local" ? "status-dot ready" : "status-dot"} />Base vectorielle</span>
                  <small>{health?.status === "ok" ? "Disponible" : "Chargement"}</small>
                </div>
                <div className="service-row">
                  <span><i className={health?.ollama_available && health.agent_model_available ? "status-dot ready" : "status-dot"} />Modèle agent</span>
                  <small>{health?.ollama_available && health.agent_model_available ? health.agent_model : "Indisponible"}</small>
                </div>
                <div className="service-row">
                  <span><i className={health?.ocr_available ? "status-dot ready" : "status-dot"} />OCR français</span>
                  <small>{health?.ocr_available ? "Disponible" : "À configurer"}</small>
                </div>
                <div className="service-row">
                  <span><i className={health?.vision_model_available ? "status-dot ready" : "status-dot"} />Analyse VLM</span>
                  <small>{health?.vision_model_available ? "Disponible" : "Optionnelle"}</small>
                </div>
                <p className="service-footnote">Les documents et modèles restent sur cet ordinateur.</p>
              </article>
              <article className="evaluation-promo">
                <span className="promo-icon">◷</span>
                <div><strong>Vérifiez la qualité du RAG</strong><p>Lancez les scénarios de test et examinez les citations.</p></div>
                <button type="button" onClick={() => setView("evaluation")}>Ouvrir l’évaluation <span>→</span></button>
              </article>
            </aside>
          </section>
          <footer className="dashboard-footer">MaintiDoc · Prototype local · Les actions de maintenance sensibles requièrent une validation humaine.</footer>
        </section>
      )}

      {view === "chat" && (
        <section className="conversation-column">
          <div className="conversation-stage">
            {messages.length === 0 ? (
              <div className="welcome-block">
                <div className="welcome-mark" aria-hidden="true">
                  <span>⚙</span>
                  <i />
                </div>
                <h1>Mainti<span>Doc</span></h1>
                <h2>Comment puis-je t'aider ? <b>👋</b></h2>
                <p>Posez vos questions sur la maintenance,<br />les documents ou tout autre sujet technique.</p>
              </div>
            ) : (
              <div className="chat-scroll">
                {messages.map((message, index) => {
                  const citation = message.response?.results[0]?.citation;
                  const imageUrl = citation
                    ? sourceImageUrl(citation, message.sourceFocus ?? message.text)
                    : undefined;
                  return (
                  <article className={`chat-row ${message.role}`} key={`${message.role}-${index}`}>
                    {message.role === "assistant" && (
                      <img src="/Avatar.png" alt="" className="message-avatar" />
                    )}
                    <div className="chat-bubble">
                      {message.text}
                      {citation?.page_url && imageUrl && (
                        <button
                          type="button"
                          className="source-preview"
                          aria-label={`Ouvrir la demi-page source en grand, page ${citation.page}`}
                          onClick={() => setPreviewImage(imageUrl)}
                        >
                          <img
                            src={imageUrl}
                            alt={`Demi-page du document contenant la source de la réponse, page ${citation.page}`}
                          />
                          <span>
                            Source : {citation.filename} · page {citation.page} · cliquer pour agrandir
                          </span>
                        </button>
                      )}
                    </div>
                  </article>
                  );
                })}
                {busy && (
                  <article className="chat-row assistant">
                    <img src="/Avatar.png" alt="" className="message-avatar" />
                    <div className="chat-bubble typing"><i /><i /><i /></div>
                  </article>
                )}
                <div ref={chatEndRef} />
              </div>
            )}
          </div>

          <form className="chat-composer" onSubmit={(event) => void ask(event)}>
            <button type="button" className="attach-control" onClick={() => photoInputRef.current?.click()} aria-label="Joindre une photo">📎</button>
            <input
              value={messageDraft}
              onChange={(event) => setMessageDraft(event.target.value)}
              placeholder={pendingQuestion ? "Votre précision..." : "Écrivez votre message.."}
              aria-label="Message"
            />
            <button type="button" className={`microphone-control ${listening ? "listening" : ""}`} onClick={startListening} aria-label={listening ? "Arrêter la dictée" : "Activer le microphone"}>
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <rect x="9" y="3" width="6" height="11" rx="3" />
                <path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3M9 21h6" />
              </svg>
            </button>
            <button type="submit" className="send-control" disabled={busy || (!messageDraft.trim() && !queryImage)} aria-label="Envoyer">➤</button>
            <input
              ref={photoInputRef}
              className="hidden-file"
              type="file"
              accept="image/jpeg,image/png,image/webp"
              onChange={(event) => setQueryImage(event.target.files?.[0] ?? null)}
            />
          </form>
        </section>
      )}

      {view === "documents" && (
        <section className="management-view">
          <header className="page-heading">
            <div><p className="dashboard-eyebrow">BASE DOCUMENTAIRE</p><h1>Documents techniques</h1><p>Manuels PDF, index textuel, tableaux et pages visuelles.</p></div>
            <button type="button" className="secondary-action" onClick={() => void refreshWorkspace()} disabled={workspaceBusy}>Actualiser la liste</button>
          </header>
          {workspaceError && <p className="workspace-alert" role="alert">{workspaceError}</p>}
          {notice && <p className="workspace-success" role="status">{notice}</p>}
          <form className="upload-card" onSubmit={(event) => void uploadDocument(event)}>
            <div><span className="upload-icon">＋</span><div><strong>Ajouter un manuel</strong><p>Le PDF sera analysé, indexé et rendu consultable par l’assistant.</p></div></div>
            <label className="file-picker">Choisir un PDF<input ref={documentInputRef} type="file" accept="application/pdf" required /></label>
            <button type="submit" className="primary-action" disabled={busy}>{busy ? "Indexation en cours…" : "Indexer le document"}</button>
          </form>
          <div className="library-heading"><h2>Bibliothèque</h2><span>{documents.length} document{documents.length === 1 ? "" : "s"}</span></div>
          {documents.length === 0 ? (
            <div className="empty-library large"><span>▤</span><p>Aucun manuel disponible.</p><small>Choisissez un fichier PDF pour commencer.</small></div>
          ) : (
            <div className="document-grid">
              {documents.map((document) => (
                <article className="document-card" key={document.document_id}>
                  <div className="document-card-top"><span className="pdf-mark">PDF</span><span className="document-state">Indexé</span></div>
                  <h3>{document.filename}</h3>
                  <p className="document-id">{document.document_id}</p>
                  <div className="document-facts">
                    <span>{document.equipment_type}</span><span>{document.page_count} pages</span><span>Révision {document.revision}</span>
                  </div>
                  <div className="document-index-info"><span>{document.text_chunks} passages texte</span><span>{document.visual_items} pages visuelles</span></div>
                  <div className="document-actions">
                    <button type="button" className="secondary-action" onClick={() => window.open(`/api/documents/${encodeURIComponent(document.document_id)}/file`, "_blank", "noopener,noreferrer")}>Ouvrir le PDF</button>
                    <button type="button" className="delete-action" disabled={documentAction === document.document_id} onClick={() => void removeDocument(document)}>
                      {documentAction === document.document_id ? "Suppression…" : "Supprimer"}
                    </button>
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>
      )}

      {view === "evaluation" && (
        <section className="management-view evaluation-view">
          <header className="page-heading">
            <div><p className="dashboard-eyebrow">QUALITÉ DU RAG</p><h1>Évaluation documentaire</h1><p>Scénarios d’alarmes connus et inconnus, classement et qualité des citations.</p></div>
            <button type="button" className="primary-action" onClick={() => void runEvaluation()} disabled={evaluationBusy}>
              {evaluationBusy ? "Évaluation en cours…" : "Lancer l’évaluation"}
            </button>
          </header>
          <p className="evaluation-note">Cette mesure vérifie la récupération et les références documentaires. Elle ne remplace pas une évaluation humaine des réponses.</p>
          {evaluationError && <p className="workspace-alert" role="alert">{evaluationError}</p>}
          {evaluationBusy && <div className="evaluation-loading"><span className="loading-spinner" />Recherche des preuves et calcul des métriques…</div>}
          {evaluation && (
            <>
              <div className="evaluation-metrics">
                <article><span>Scénarios</span><strong>{evaluation.case_count}</strong></article>
                <article><span>Recall@5</span><strong>{formatPercent(evaluation.recall_at_5)}</strong></article>
                <article><span>nDCG@5</span><strong>{formatPercent(evaluation.ndcg_at_5)}</strong></article>
                <article><span>MRR@10</span><strong>{formatPercent(evaluation.mrr_at_10)}</strong></article>
                <article><span>Citations trouvées</span><strong>{formatPercent(evaluation.citation_accuracy)}</strong></article>
                <article><span>Texte attendu retrouvé</span><strong>{formatPercent(evaluation.text_accuracy)}</strong></article>
              </div>
              <div className="evaluation-table-wrap">
                <table className="evaluation-table">
                  <thead><tr><th>Scénario</th><th>Résultat</th><th>Citation</th><th>Texte</th><th>Rang</th></tr></thead>
                  <tbody>{evaluation.cases.map((testCase) => (
                    <tr key={testCase.id}>
                      <td>{testCase.id}</td>
                      <td><span className={`test-result ${testCase.hit ? "pass" : "fail"}`}>{testCase.hit ? "Conforme" : "À revoir"}</span></td>
                      <td>{testCase.citation_present ? "Trouvée" : "Manquante"}</td>
                      <td>{testCase.text_present ? "Retrouvé" : "Manquant"}</td>
                      <td>{testCase.expected_rank ?? "—"}</td>
                    </tr>
                  ))}</tbody>
                </table>
              </div>
            </>
          )}
        </section>
      )}

      {view === "maintenance" && (
        <section className="management-view maintenance-view">
          <header className="page-heading">
            <div><p className="dashboard-eyebrow">CONNECTEUR MCP · VALIDATION HUMAINE</p><h1>Maintenance & interventions</h1><p>Historique des équipements, tickets et journal d’audit local.</p></div>
          </header>
          <McpPanel role={LOCAL_ROLE} />
        </section>
      )}

      {view === "chat" && (
        <aside className="right-assistant">
          {notice && <p className="assistant-notice">{notice}</p>}
          <div className="assistant-bubble">
            <span>✦</span>
            <div>
              <strong>Bonjour ! 😊</strong>
              <p>Je suis votre assistant technique.<br />Comment puis-je vous aider ?</p>
            </div>
          </div>
          <div className="avatar-halo">
            <img src="/Avatar.png" alt="Portrait humain de l’assistante MaintiDoc" />
          </div>
          <div className="voice-dock">
            <div className="waveform left" aria-hidden="true">
              {Array.from({ length: 6 }).map((_, index) => <i key={index} />)}
            </div>
            <button type="button" className={`${speaking ? "voice-active" : ""} speaker-control`} onClick={speakLastResponse} aria-label={speaking ? "Arrêter la lecture" : "Lire la réponse"}>
              {speaking ? (
                <span aria-hidden="true">■</span>
              ) : (
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <rect x="9" y="3" width="6" height="11" rx="3" />
                  <path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3M9 21h6" />
                </svg>
              )}
            </button>
            <div className="waveform right" aria-hidden="true">
              {Array.from({ length: 6 }).map((_, index) => <i key={index} />)}
            </div>
          </div>
        </aside>
      )}

      {previewImage && (
        <div
          className="source-image-overlay"
          role="dialog"
          aria-modal="true"
          aria-label="Extrait agrandi du document"
          onClick={(event) => {
            if (event.target === event.currentTarget) setPreviewImage("");
          }}
        >
          <button
            type="button"
            className="source-image-close"
            aria-label="Fermer l'extrait"
            onClick={() => setPreviewImage("")}
          >
            ×
          </button>
          <img src={previewImage} alt="Demi-page agrandie contenant l’extrait source" />
        </div>
      )}

    </main>
  );
}

export default App;
