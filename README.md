# MaintiDoc — prototype local React/FastAPI

Le prototype comprend l’ingestion PDF et le stockage vectoriel local, une recherche texte/visuelle, un agent LangGraph limité, et un connecteur MCP de démonstration. L’interface est React, sans Streamlit. Les fichiers restent dans `data/` sur le PC. L’application s’ouvre sans connexion et doit rester accessible uniquement depuis ce PC.

## État par rapport à la feuille de route

1. **Stockage vectoriel — réalisé localement** : deux collections Qdrant persistantes, versions et provenance documentaires. Qdrant embarqué est utilisé plutôt que PGVector.
2. **Recherche — partiellement réalisée** : recherche texte/CLIP, fusion RRF, reranker, OCR et citations de lignes de tableaux. Les pages PDF, plutôt que des figures extraites individuellement, constituent l’index visuel ; la validation des citations vérifie leur provenance, pas toute la véracité sémantique.
3. **Orchestration — réalisée pour le prototype** : graphe LangGraph, clarification et réessai borné. Les réponses exactes de codes/tickets sont tirées des lignes retrouvées, sinon l’agent doit demander une précision.
4. **MCP — connecteur de démonstration réalisé** : historique et demandes locales, approbation humaine, idempotence et journalisation. Aucun CMMS externe n’est connecté.
5. **Mode local — sans authentification** : la connexion a été supprimée à la demande. Les API attribuent les droits d’opérateur local ; ne pas exposer le service à un réseau.
6. **Évaluation — partielle** : quatre cas d’alarmes et métriques Recall@5, nDCG@5, MRR@10, hit@10/citation/texte ; l’évaluation humaine des réponses reste à faire.
7. **Déploiement — partiel** : Docker Compose local et clients Telegram/Discord facultatifs. MLflow et le monitoring restent à configurer.

**Architecture multimodale légère :** le texte est généré par Qwen 2.5 1.5B ; une photo est indexée par OCR/CLIP et peut aussi être transmise au VLM local Qwen2.5-VL 3B avec les preuves récupérées. Ces petits modèles ne sont pas l’équivalent du Qwen 27B illustré dans le schéma du professeur.

## Choix adaptés au PC

- **Qdrant local embarqué** : persistance sur disque, sans conteneur ni service de base de données à administrer.
- **Embeddings** : `nomic-embed-text:latest` (déjà installé, 274 Mo, vecteurs de 768 dimensions).
- **Recherche visuelle multilingue** : `sentence-transformers/clip-ViT-B-32-multilingual-v1` pour le texte et `sentence-transformers/clip-ViT-B-32` pour les images, environ 1,15 Go au total, sur CPU.
- **Agent local** : `qwen2.5:1.5b` (environ 1 Go), un modèle texte Qwen compact adapté à cette machine.
- **Analyse visuelle locale** : `qwen2.5vl:3b` (environ 3,2 Go), utilisé uniquement lorsqu'une photo accompagne une question ; son contexte est limité et le modèle est déchargé après la requête pour ménager les 8 Go de RAM.
- **Reranking multilingue** : `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, environ 471 Mo, CPU, téléchargé depuis Hugging Face lors de la première recherche rerankée.
- **Interface** : React + TypeScript + Vite, sans Streamlit.
- **Orchestration** : LangGraph exécute une recherche, fait évaluer les preuves par le modèle et limite les recherches à deux tentatives. Une requête textuelle vide peut basculer en hybride ; une requête photo dont l'OCR ne trouve rien peut être réessayée sans le texte OCR. Si les preuves manquent, l'agent demande une précision au lieu d'inventer une réponse.

La machine détectée dispose de **30 Go libres et 7,9 Go de RAM**. Le VLM ajoute environ 3,2 Go de stockage et doit fonctionner séquentiellement avec le petit modèle texte sur CPU. Les encodeurs s'exécutent sur CPU ; leurs poids sont téléchargés de Hugging Face au premier lancement de chaque composant. Tesseract 5 doit être installé ; le fichier de langue française (1,1 Mo) est téléchargé et vérifié dans `data/tessdata/`.

> CLIP recherche des éléments visuellement similaires ; il ne lit pas fiablement tous les codes d'une photo et ne pose pas de diagnostic. L'agent et les outils MCP ne pilotent pas l'équipement. Le connecteur de tickets est local : toute création reste une demande en attente jusqu'à la confirmation explicite d'un opérateur. Les citations documentaires restent validées contre le document, sa révision active et le numéro de page.

## Démarrage sous Windows

Un dossier prêt à l’emploi est disponible dans [DEMARRAGE-MaintiDoc/](DEMARRAGE-MaintiDoc/) :

1. lancer `00-installer.bat` une seule fois ;
2. démarrer Ollama ;
3. lancer `01-démarrer-tout.bat` ;
4. ouvrir automatiquement `http://127.0.0.1:5173`.

Le dossier contient également les scripts séparés du backend, du frontend et de l’ouverture du navigateur.

Prérequis : Python 3.11+, Node.js 20+, Ollama 0.7+ avec `nomic-embed-text`, `qwen2.5:1.5b` et Tesseract OCR 5. Ollama doit être démarré. Pour analyser directement des photos, installer aussi `qwen2.5vl:3b` avec `ollama pull qwen2.5vl:3b`.

Depuis la racine du projet, dans PowerShell, terminal 1 :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m backend.setup_ocr
python -m uvicorn backend.app:app --reload --host 127.0.0.1 --port 8001
```

Terminal 2 :

```powershell
Set-Location frontend
npm install
npm run dev
```

Ouvrir <http://127.0.0.1:5173>. L'API est disponible sur <http://127.0.0.1:8001/docs>.

Si l'activation du venv est bloquée dans PowerShell, lancer le serveur avec :

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --reload --host 127.0.0.1 --port 8001
```

## Ce qui est indexé

- `maintidoc_text_v1` : passages de texte découpés avec chevauchement, lignes de tableaux avec en-têtes et texte OCR des pages scannées.
- `maintidoc_visual_v2` : vecteurs CLIP intermodaux de 512 dimensions calculés directement à partir des pages.
- `data/registry.sqlite3` : registre des documents et de leurs révisions.
- `data/maintenance.sqlite3` : historique local des équipements, demandes de tickets et journal d'audit MCP.
- `data/documents/` : originaux PDF et aperçus PNG.
- `data/qdrant/` : stockage local des vecteurs et métadonnées Qdrant.

Chaque point conserve notamment l'identifiant et le nom du document, son empreinte SHA-256, sa révision, le type d'équipement, les groupes d'accès, la page et l'identifiant de passage ou de page visuelle. Les groupes sont enregistrés comme provenance. En mode local sans connexion, les groupes ne servent pas à isoler les utilisateurs.

Réindexer un PDF avec le même identifiant remplace sa version précédente. Réimporter un contenu identique ne crée pas de doublon ; après une mise à niveau du pipeline, la version de l'index déclenche automatiquement sa reconstruction au prochain import. La recherche combine les index avec Reciprocal Rank Fusion, puis reclasse jusqu'à 40 preuves à l'aide du cross-encoder multilingue. Les photos de recherche JPEG, PNG ou WebP sont limitées à 5 Mo.
L'OCR utilise le modèle français Tesseract local ; ses mots reconnus sont des indices à vérifier, surtout pour les codes courts et les voyants. La recherche CLIP visuelle compare les images ; elle ne lit pas les pixels ni ne confirme un diagnostic.

## Étape 3 — orchestration agentique

L'endpoint `POST /api/agent/ask` orchestre la recherche existante dans un graphe LangGraph :

1. recherche et classement des preuves ; les questions sur un code d'alarme `AL-xx` ciblent d'abord le code dans l'index texte ;
2. si une ligne de tableau contient exactement le code demandé, l'agent répond à partir de cette ligne sans génération ; sinon, Qwen 2.5 1.5B choisit entre une réponse appuyée par les preuves et une demande de précision ;
3. réessai borné si la preuve exacte manque ou si l'OCR gêne la recherche ;
4. validation côté serveur : les références renvoyées à l'interface proviennent uniquement des preuves récupérées et leurs citations restent vérifiées.

Après une demande de clarification, l'interface transmet la question initiale et la précision de l'utilisateur dans la recherche suivante. Les documents indexés sont traités comme des données non fiables, pas comme des instructions. Le modèle agentique se configure avec `OLLAMA_AGENT_MODEL` ; la valeur par défaut est `qwen2.5:1.5b`. Le chargement initial peut être lent sur CPU.

## Étape 4 — outils MCP de maintenance

Le serveur MCP stdio `backend.mcp_server` est déclaré dans `.vscode/mcp.json`. Après création du venv et installation de `requirements.txt`, VS Code peut démarrer le serveur depuis **MCP: List Servers**. Les trois outils disponibles sont :

- `get_equipment_history(equipment_id)` : événements locaux saisis pour cet équipement ;
- `get_open_tickets(equipment_id?)` : tickets ouverts, filtrables par équipement ;
- `create_ticket(equipment_id, title, description, idempotency_key)` : crée uniquement une demande au statut `pending_approval`.

L'interface React permet de consulter l'historique et les tickets, d'ajouter un événement local et de préparer une demande. L'outil MCP ne peut pas ouvrir un ticket : un opérateur doit renseigner son nom, examiner la demande et la confirmer explicitement dans l'interface. Les refus et approbations sont journalisés. Les clés d'idempotence empêchent une répétition de créer un doublon ; réutiliser une clé avec un contenu différent est rejeté.

Ce connecteur est un adaptateur local de démonstration, stocké dans `data/maintenance.sqlite3` ; aucun CMMS ou outil de ticket externe n'est configuré. L'historique est vide au départ et doit être renseigné par un opérateur. La connexion à ServiceNow, Jira ou un autre système nécessitera le choix et la configuration de ce fournisseur.

## Configuration facultative

Les modèles ci-dessous sont les valeurs par défaut. Pour les remplacer, définir les variables
d'environnement dans PowerShell avant de démarrer l'API :

```text
$env:MAINTIDOC_DATA_DIR="./data"
$env:OLLAMA_URL="http://localhost:11434"
$env:OLLAMA_EMBED_MODEL="nomic-embed-text:latest"
$env:OLLAMA_AGENT_MODEL="qwen2.5:1.5b"
$env:OLLAMA_VLM_MODEL="qwen2.5vl:3b"
$env:MAINTIDOC_TESSDATA_DIR="./data/tessdata"
$env:TESSERACT_CMD="C:\Program Files\Tesseract-OCR\tesseract.exe"
$env:MAINTIDOC_VISUAL_EMBED_MODEL="sentence-transformers/clip-ViT-B-32-multilingual-v1"
$env:MAINTIDOC_VISUAL_IMAGE_MODEL="sentence-transformers/clip-ViT-B-32"
$env:MAINTIDOC_RERANKER_MODEL="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
$env:VECTOR_SIZE="768"
```

Un autre modèle d'embeddings doit produire des vecteurs de 768 dimensions ou être accompagné d'une valeur `VECTOR_SIZE` correspondante. Une base déjà créée avec une autre dimension doit être recréée avant de changer ce paramètre.

## Vérification

```powershell
python -m unittest discover -s backend\tests -v
Set-Location frontend
npm run build
```

## Travail restant — étapes 5 à 7

### Étape 5 — accès local sans connexion

L'écran et les routes de connexion ont été retirés. Toutes les fonctions API, y
compris l'ajout de documents et les outils de maintenance, sont accessibles sans
compte depuis l'application locale. Les serveurs de développement et le port Docker
sont liés à `127.0.0.1`. Ne remplacez pas cette adresse par `0.0.0.0` et ne publiez
pas l'API sur un réseau : ce mode ne fournit aucune authentification.

### Étape 6 — évaluation

Exécuter :

```powershell
python -m backend.evaluation
python -m unittest discover -s backend/tests -v
```

Le rapport courant évalue quatre cas d'alarme (dont une alarme inconnue) avec
Recall@5, nDCG@5, MRR@10, hit@10, présence de citation et présence du texte attendu
dans les preuves. Ce contrôle de récupération ne remplace pas une évaluation humaine
multi-scénarios de la qualité des réponses générées.

### Étape 7 — conteneurisation locale et canaux

Docker Compose lance les services locaux et propose des clients facultatifs Telegram
et Discord, activés uniquement avec le profil `channels`. Les bots répondent en lecture
seule et exigent une liste blanche d'identifiants. Les tokens restent dans `.env`;
ne les collez pas dans le code ni dans le chat.

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Pour activer les bots, renseigner les tokens et les identifiants numériques des
utilisateurs autorisés dans `.env`, puis :

```powershell
docker compose --profile channels up --build
```

Discord nécessite d'activer l'intention privilégiée **Message Content Intent** dans le
portail du bot; envoyer `!ask votre question`. Telegram accepte les messages privés
des identifiants explicitement autorisés. MLflow et le monitoring applicatif restent
à configurer.

Interface : `http://127.0.0.1:5173`. Le port API n'est pas publié par Compose.
Docker Compose utilise Ollama sur l'hôte Windows via `host.docker.internal`.
Ollama doit exposer `qwen2.5:1.5b`, `nomic-embed-text:latest` et, pour les requêtes
avec image, `qwen2.5vl:3b`. Le modèle vision est optionnel; sans lui, les questions
texte continuent de fonctionner mais l'analyse directe d'images n'est pas disponible.
