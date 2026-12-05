# 🛒 AI Customer Support Agent – E-Commerce Store

An intelligent, stateful customer support agent built with **LangGraph**, **Google Gemini**, **ChromaDB (Agentic RAG)**, **SQLite**, and **Streamlit**, featuring **Human-in-the-Loop (HITL)** approval for sensitive database actions and **LangSmith** observability.

---

## ✨ Key Features

- **Stateful LangGraph Orchestration:** Custom `TypedDict` graph state (`Etat`) using reducers (`add_messages`, `operator.add`) to track conversation history, a validation audit log, and LLM call metrics.
- **Agentic RAG Pipeline:** Indexes a 10-page store policy PDF (`politique_boutique.pdf`) into a persistent **ChromaDB** vector store using `gemini-embedding-001`, allowing the agent to dynamically query delivery, payment, cancellation, and return rules without hallucinating.
- **Parameterized SQLite Tools:** Read and write tools to inspect order status, calculate days elapsed since delivery, cancel pending orders, and register product return requests safely against SQL injection.
- **Human-in-the-Loop (HITL) Validation:** Sensitive write operations (`annuler_commande`, `creer_retour`) automatically pause graph execution via LangGraph's `interrupt()` and wait for a human supervisor to approve or reject via `Command(resume=...)`.
- **Zero-Copy Streamlit UI:** Reads conversation history, pending interrupts, LLM call counts, and the validation audit trail directly from LangGraph's `InMemorySaver` checkpointer (`app.get_state`).
- **End-to-End Observability:** Native tracing and graph debugging with **LangSmith** and **LangGraph Studio**.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    START(["START (Customer Query)"]) --> agent["agent<br/>(Gemini + System Prompt)"]
    agent -. "no tool calls" .-> END(["END (Final Response)"])
    agent -. "read-only tool" .-> outils["outils (ToolNode)<br/>chercher_politique · consulter_commande<br/>annuler_commande · creer_retour"]
    agent -. "sensitive write tool" .-> validation["validation<br/>interrupt(): Human Decision"]
    validation -. "oui (approved)" .-> outils
    validation -. "non (rejected)" .-> agent
    outils --> agent
```

### Agent Tools

| Tool | Source | Type | Description |
| :--- | :--- | :--- | :--- |
| `chercher_politique` | ChromaDB | Read | Searches official store policies (shipping, returns, cancellations, payment). |
| `consulter_commande` | SQLite | Read | Retrieves customer, product, amount, status, and days since delivery. |
| `annuler_commande` | SQLite | **Write (HITL)** | Cancels an order (only allowed if status is `'en préparation'`). |
| `creer_retour` | SQLite | **Write (HITL)** | Registers a return request with reason (only for delivered orders within 14 days). |

---

## 🛠️ Tech Stack

- **Orchestration:** [LangGraph](https://github.com/langchain-ai/langgraph), [LangChain Core](https://github.com/langchain-ai/langchain)
- **LLM & Embeddings:** Google Gemini (`gemini-2.5-flash` & `gemini-embedding-001`) via `langchain-google-genai`
- **Vector Database (RAG):** ChromaDB (`langchain-chroma`), `pypdf`
- **Relational Database:** SQLite3
- **Frontend UI:** Streamlit
- **Observability & Package Management:** LangSmith, LangGraph Studio, `uv`

---

## 📂 Project Structure

```text
projet_boutique/
├── agent_boutique_state.py   # LangGraph StateGraph, RAG tool, HITL node & conditional router
├── app_streamlit_state.py    # Streamlit chat UI synced directly with graph state
├── indexer.py                # One-time PDF chunking & ChromaDB embedding script
├── outils_base.py            # SQLite demo database setup & parameterized SQL tools
├── politique_boutique.pdf    # Official e-commerce terms & conditions (RAG knowledge source)
├── graphe_agent.png          # Graph architecture diagram displayed in the UI sidebar
├── studio.py                 # Optional entrypoint for LangGraph Studio
├── langgraph.json            # Optional configuration for LangGraph CLI / Studio
├── pyproject.toml            # Project metadata & dependencies (managed by uv)
├── uv.lock                   # Locked dependency versions
└── .env                      # API keys & model configuration (git-ignored)
```

---

## 🚀 Getting Started

### 1. Prerequisites
- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/)** package manager
- A **Google Gemini API Key** ([Google AI Studio](https://aistudio.google.com/))

### 2. Clone & Install Dependencies
```bash
git clone [https://github.com/<your-username>/<your-repo-name>.git](https://github.com/AdamHadhri/ecommerce-assistant)
cd ecommerce-assistant
uv sync
```

### 3. Configure Environment Variables
Create a `.env` file in the project root:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
MODELE=gemini-2.5-flash
EMBEDDINGS=gemini-embedding-001

# Optional: LangSmith Tracing
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_pt_your_langsmith_key_here
LANGSMITH_PROJECT=agent-boutique
```

### 4. Index the Store Policy (Run Once)
Build the persistent ChromaDB vector index (`./chroma_db`) from `politique_boutique.pdf`:
```bash
uv run indexer.py
```

### 5. Launch the Streamlit App
```bash
uv run streamlit run app_streamlit_state.py
```
Open **http://localhost:8501** in your browser.

---

## 🧪 Demo Orders & Test Scenarios

The SQLite database (`boutique.db`) initializes automatically with 4 demo orders using relative dates so test cases remain valid on any date:

| Order ID | Customer | Product | Status | Delivery Date | Expected Scenario |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1001** | Amine Trabelsi | Clavier mécanique | `en préparation` | — | Cancellation allowed (triggers HITL) |
| **1002** | Sarra Ben Ali | Écran 24 pouces | `expédiée` | — | Cancellation refused (already shipped) |
| **1003** | Yassine Kammoun | Souris sans fil | `livrée` | 10 days ago | Return allowed (< 14 days, triggers HITL) |
| **1004** | Mariem Gargouri | Casque audio | `livrée` | 30 days ago | Return refused (> 14-day window) |

### Sample Prompts to Try
1. **Policy RAG lookup:** *"Quels sont les délais de livraison ?"*
2. **SQL order check:** *"Où en est la commande 1002 ?"*
3. **Order cancellation + HITL approval:** *"Annule ma commande 1001"*
4. **Product return + HITL approval:** *"J'ai reçu la commande 1003 mais la souris ne marche pas, je peux la retourner ? Si oui, fais la demande."*
5. **Policy-enforced refusal:** *"Je veux retourner la commande 1004, le casque ne me plaît plus."*

---

## 🔍 Debugging with LangGraph Studio (Optional)

To inspect graph execution, state transitions, and interrupts visually in **LangGraph Studio**:

```bash
uv add "langgraph-cli[inmem]" colorama
uv run langgraph dev --no-reload --allow-blocking
```

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
