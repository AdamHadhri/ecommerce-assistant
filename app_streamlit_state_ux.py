"""Interface Streamlit améliorée (UI/UX) — version avec state LangGraph.

Conserve l'architecture « zéro copie d'historique » : les messages, les appels
d'outils, les interruptions (validation humaine) et le journal sont lus
directement depuis l'état du graphe (`app.get_state` / `app.get_state_history`).

Nouveautés UX/UI :
- Accueil interactif avec scénarios en 1 clic et menu d'actions rapides
- Suivi d'exécution temps réel nœud par nœud (`app.stream` + `st.status`)
- Trace transparente des outils SQL & extraits RAG ChromaDB (repliable)
- Carte de validation superviseur enrichie avec contexte SQL de la commande
- Tableau de bord SQL interactif (suivi/annulation/retour en 1 clic + création de commandes test)
- Explorateur de la politique (CGV) + testeur de recherche vectorielle RAG en direct
- Multi-sessions (plusieurs discussions clientes) avec export Markdown

Lancement :
    uv run python -m streamlit run app_streamlit_state_ux.py
"""
from __future__ import annotations

import ast
import re
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agent_boutique_state import app, vector_store
from indexer import FICHIER_PDF, load_pdf
from outils_base import BASE, creer_base

# ---------- Configuration de la page ----------
st.set_page_config(
    page_title="Service Client — Boutique Tech TN",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styles CSS adaptatifs (clair & sombre) ----------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 3.6rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    .hero-banner {
        border: 1px solid rgba(128, 128, 128, 0.22);
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12), rgba(59, 130, 246, 0.09));
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        margin-top: 0.25rem;
        margin-bottom: 1.1rem;
        box-sizing: border-box;
    }
    .hero-title {
        font-size: 1.4rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.35;
        word-wrap: break-word;
    }
    .hero-sub {
        opacity: 0.82;
        font-size: 0.93rem;
        line-height: 1.45;
        margin-top: 0.35rem;
    }
    .approval-card {
        border: 2px solid rgba(245, 158, 11, 0.65);
        background: rgba(245, 158, 11, 0.08);
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin: 0.8rem 0 1rem 0;
    }
    .rule-card {
        border: 1px solid rgba(128, 128, 128, 0.22);
        background: rgba(128, 128, 128, 0.04);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        height: 100%;
    }
    .order-meta {
        font-size: 0.86rem;
        opacity: 0.82;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Constantes & métadonnées UI ----------
VUES = [
    "💬 Service client",
    "📦 Commandes",
    "📜 Politique",
]

STATUT_BADGES: dict[str, tuple[str, str]] = {
    "en préparation": ("orange", "🟡 En préparation"),
    "expédiée": ("blue", "🔵 Expédiée"),
    "livrée": ("green", "🟢 Livrée"),
    "annulée": ("red", "🔴 Annulée"),
    "retour demandé": ("violet", "🟣 Retour demandé"),
}

OUTIL_META: dict[str, tuple[str, str]] = {
    "chercher_politique": ("📜", "Vérification des conditions de vente"),
    "consulter_commande": ("🔎", "Consultation du dossier de commande"),
    "annuler_commande": ("❌", "Demande d'annulation de commande"),
    "creer_retour": ("↩️", "Demande de retour produit"),
}

SCENARIOS_DEMO = [
    {
        "icone": "🚚",
        "titre": "Livraison & frais",
        "badge": "Politique",
        "couleur": "blue",
        "desc": "Vérifier les délais en Tunisie et le seuil de gratuité.",
        "prompt": "Quels sont les délais et les frais de livraison ?",
    },
    {
        "icone": "📦",
        "titre": "Suivre la commande #1002",
        "badge": "Suivi",
        "couleur": "green",
        "desc": "Consulter l'état d'un écran 24\" en cours d'acheminement.",
        "prompt": "Où en est la commande 1002 ?",
    },
    {
        "icone": "❌",
        "titre": "Annuler la commande #1001",
        "badge": "Validation",
        "couleur": "orange",
        "desc": "Commande en préparation : déclenche la validation responsable.",
        "prompt": "Annule ma commande 1001 s'il te plaît.",
    },
    {
        "icone": "🖱️",
        "titre": "Retour #1003 (défectueux, J+10)",
        "badge": "Validation",
        "couleur": "violet",
        "desc": "Souris livrée il y a 10 jours (≤ 14 j) : retour éligible.",
        "prompt": "J'ai reçu la commande 1003 mais la souris ne marche pas, je peux la retourner ?",
    },
    {
        "icone": "🎧",
        "titre": "Retour #1004 (hors délai, J+30)",
        "badge": "Hors délai",
        "couleur": "red",
        "desc": "Casque livré il y a 30 jours (> 14 j) : refus automatique.",
        "prompt": "Je veux retourner la commande 1004, le casque ne me plaît plus.",
    },
    {
        "icone": "💳",
        "titre": "Paiement & remboursement",
        "badge": "Politique",
        "couleur": "gray",
        "desc": "Moyens de paiement acceptés et délais de remboursement.",
        "prompt": "Quels moyens de paiement acceptez-vous et sous quel délai remboursez-vous ?",
    },
]

REGLES_SYNTHESE = [
    ("🚚 Livraison", "2 à 4 jours ouvrables partout en Tunisie. Gratuite dès **200 DT**, sinon **7 DT**."),
    ("💳 Paiement", "Paiement à la livraison (espèces), carte bancaire sécurisée ou virement."),
    ("❌ Annulation", "Possible **uniquement** si la commande a le statut `en préparation`."),
    ("↩️ Délai de retour", "**14 jours** max après la livraison, produit complet dans son emballage d'origine."),
    ("🛠️ Produit défectueux", "Échange ou remboursement sous 14 j (frais offerts). Au-delà : garantie **12 mois**."),
    ("💰 Remboursement", "Effectué sous **7 jours ouvrables** après contrôle du retour ou annulation."),
]


# ---------- Fonctions utilitaires SQL & PDF ----------
@st.cache_resource
def initialiser_base_au_demarrage() -> bool:
    """Crée la base de démonstration une seule fois au lancement du serveur."""
    if not Path(BASE).exists():
        creer_base()
    else:
        # S'assure que les tables existent
        con = sqlite3.connect(BASE)
        existe = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='commandes'"
        ).fetchone()
        con.close()
        if not existe:
            creer_base()
    return True


def charger_commandes() -> list[dict]:
    """Lit toutes les commandes depuis SQLite avec le nombre de jours depuis livraison."""
    con = sqlite3.connect(BASE)
    con.row_factory = sqlite3.Row
    lignes = con.execute(
        """
        SELECT
            id,
            client,
            produit,
            montant,
            statut,
            date_livraison,
            CASE
                WHEN date_livraison IS NOT NULL
                THEN CAST(julianday('now') - julianday(date_livraison) AS INTEGER)
                ELSE NULL
            END AS jours_depuis_livraison
        FROM commandes
        ORDER BY id ASC
        """
    ).fetchall()
    con.close()
    return [dict(r) for r in lignes]


def charger_retours() -> list[dict]:
    """Lit les demandes de retour enregistrées dans SQLite."""
    con = sqlite3.connect(BASE)
    con.row_factory = sqlite3.Row
    lignes = con.execute(
        """
        SELECT r.id, r.commande_id, c.client, c.produit, r.motif, r.date_demande
        FROM retours r
        LEFT JOIN commandes c ON c.id = r.commande_id
        ORDER BY r.id DESC
        """
    ).fetchall()
    con.close()
    return [dict(r) for r in lignes]


def obtenir_commande(numero: int) -> dict | None:
    """Récupère les détails d'une commande spécifique pour enrichir les cartes UI."""
    for cmd in charger_commandes():
        if cmd["id"] == numero:
            return cmd
    return None


def ajouter_commande_test(
    client: str, produit: str, montant: float, statut: str, jours_livraison: int | None
) -> int:
    """Insère une nouvelle commande de test dans SQLite et retourne son numéro."""
    con = sqlite3.connect(BASE)
    prochain_id = (
        con.execute("SELECT COALESCE(MAX(id), 1000) + 1 FROM commandes").fetchone()[0]
    )
    if statut in ("livrée", "retour demandé") and jours_livraison is not None:
        con.execute(
            "INSERT INTO commandes VALUES (?, ?, ?, ?, ?, date('now', ?))",
            (prochain_id, client, produit, montant, statut, f"-{jours_livraison} days"),
        )
    else:
        con.execute(
            "INSERT INTO commandes VALUES (?, ?, ?, ?, ?, NULL)",
            (prochain_id, client, produit, montant, statut),
        )
    con.commit()
    con.close()
    return prochain_id


@st.cache_data
def charger_pages_politique() -> list[dict]:
    """Charge les pages du PDF de politique pour consultation directe dans l'UI."""
    pdf_path = Path(FICHIER_PDF)
    if not pdf_path.exists():
        return []
    docs = load_pdf(str(pdf_path))
    return [
        {"page": d.metadata.get("page", i) + 1, "texte": d.page_content.strip()}
        for i, d in enumerate(docs)
    ]


# ---------- Gestion légère des sessions dans Streamlit ----------
def initialiser_sessions() -> None:
    initialiser_base_au_demarrage()
    if "threads" not in st.session_state or not st.session_state.threads:
        tid = str(uuid.uuid4())
        st.session_state.threads = [
            {
                "id": tid,
                "titre": "Discussion #1",
                "heure": datetime.now().strftime("%H:%M"),
            }
        ]
        st.session_state.thread_id = tid
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = st.session_state.threads[0]["id"]
    if "vue_active" not in st.session_state or st.session_state.vue_active not in VUES:
        st.session_state.vue_active = VUES[0]
    if st.session_state.get("_prochaine_vue"):
        st_vue = st.session_state.pop("_prochaine_vue")
        st.session_state.vue_active = st_vue if st_vue in VUES else VUES[0]
    if "prompt_en_attente" not in st.session_state:
        st.session_state.prompt_en_attente = None


def creer_nouvelle_discussion() -> None:
    tid = str(uuid.uuid4())
    num = len(st.session_state.threads) + 1
    st.session_state.threads.insert(
        0,
        {
            "id": tid,
            "titre": f"Discussion #{num}",
            "heure": datetime.now().strftime("%H:%M"),
        },
    )
    st.session_state.thread_id = tid
    st.session_state._prochaine_vue = VUES[0]


def planifier_question(texte: str) -> None:
    """Envoie une question à l'agent et bascule automatiquement sur la vue discussion."""
    st.session_state.prompt_en_attente = texte
    st.session_state._prochaine_vue = VUES[0]


def mettre_a_jour_titre_thread(thread_id: str, question: str) -> None:
    """Donne automatiquement un titre lisible à la discussion dès le 1er message."""
    for t in st.session_state.threads:
        if t["id"] == thread_id and t["titre"].startswith("Discussion #"):
            extrait = question.strip().replace("\n", " ")
            t["titre"] = (extrait[:30] + "…") if len(extrait) > 30 else extrait
            break


# ---------- Structuration des messages lus depuis l'état LangGraph ----------
def grouper_tours_conversation(messages: list) -> list[dict]:
    """Regroupe les messages bruts du graphe en tours lisibles (client / outils+assistant)."""
    tours: list[dict] = []
    etapes_outils: list[dict] = []
    index_appels: dict[str, dict] = {}

    for m in messages:
        if m.type == "human":
            etapes_outils = []
            index_appels = {}
            tours.append({"role": "user", "texte": m.text})

        elif m.type == "ai":
            for tc in getattr(m, "tool_calls", []) or []:
                entree = {
                    "id": tc.get("id", ""),
                    "name": tc.get("name", "outil"),
                    "args": tc.get("args", {}),
                    "resultat": None,
                    "status": "pending",
                }
                etapes_outils.append(entree)
                if entree["id"]:
                    index_appels[entree["id"]] = entree

            if m.text:
                tours.append(
                    {
                        "role": "assistant",
                        "texte": m.text,
                        "outils": list(etapes_outils),
                    }
                )
                etapes_outils = []
                index_appels = {}

        elif m.type == "tool":
            cible = index_appels.get(getattr(m, "tool_call_id", ""))
            if cible is not None:
                cible["resultat"] = m.text
                cible["status"] = getattr(m, "status", "success") or "success"
            else:
                etapes_outils.append(
                    {
                        "id": getattr(m, "tool_call_id", ""),
                        "name": getattr(m, "name", "outil"),
                        "args": {},
                        "resultat": m.text,
                        "status": getattr(m, "status", "success") or "success",
                    }
                )

    # Si le graphe est en pause (interrupt) avant la réponse finale de l'assistant
    if etapes_outils:
        tours.append({"role": "pending_tools", "outils": list(etapes_outils)})

    return tours


def formater_texte_action(texte: str) -> str:
    """Transforme une trace brute (`annuler_commande {'numero': 1001}`) en phrase lisible."""
    prefixe = ""
    reste = texte.strip()
    if reste.startswith("✅ validé :"):
        prefixe = "✅ Validé — "
        reste = reste.removeprefix("✅ validé :").strip()
    elif reste.startswith("❌ refusé :"):
        prefixe = "❌ Refusé — "
        reste = reste.removeprefix("❌ refusé :").strip()

    m = re.match(r"^(\w+)\s+(\{.*\})$", reste)
    if m:
        nom_fn, brut_args = m.group(1), m.group(2)
        try:
            args = ast.literal_eval(brut_args)
        except Exception:
            args = {}
        num = args.get("numero", "")
        motif = args.get("motif", "")
        if nom_fn == "annuler_commande":
            return f"{prefixe}Annulation de la commande #{num}"
        if nom_fn == "creer_retour":
            detail_motif = f" ({motif})" if motif else ""
            return f"{prefixe}Retour de la commande #{num}{detail_motif}"
        icone, libelle = OUTIL_META.get(nom_fn, ("", nom_fn))
        return f"{prefixe}{icone} {libelle}".strip()
    return texte


def exporter_conversation_markdown(messages: list, journal: list[str], thread_id: str) -> str:
    """Génère une transcription Markdown téléchargeable de la session courante."""
    lignes = [
        "# Transcription Service Client — Boutique Tech TN",
        f"- **Session** : `{thread_id[:8]}`",
        f"- **Exporté le** : {datetime.now().strftime('%d/%m/%Y à %H:%M')}",
        "",
        "## Échanges",
    ]
    for m in messages:
        if m.type == "human":
            lignes.append(f"\n### 👤 Client\n{m.text}\n")
        elif m.type == "ai" and m.text:
            lignes.append(f"\n### 🤖 Assistant\n{m.text}\n")
        elif m.type == "tool" and m.text:
            lignes.append(f"- 🔎 *Vérification* : {m.text[:180]}")

    if journal:
        lignes.append("\n## Décisions superviseur")
        for entree in journal:
            lignes.append(f"- {formater_texte_action(entree)}")
    return "\n".join(lignes)


def executer_graphe_avec_suivi(entree, config: dict) -> None:
    """Exécute `app.stream` avec affichage temps réel des étapes franchies."""
    with st.status("Traitement de votre demande en cours…", expanded=True) as status:
        try:
            for evenement in app.stream(entree, config, stream_mode="updates"):
                if "agent" in evenement:
                    msg = evenement["agent"]["messages"][-1]
                    appels = getattr(msg, "tool_calls", []) or []
                    if appels:
                        libelles = ", ".join(
                            OUTIL_META.get(a["name"], ("🔎", "Vérification"))[1].lower()
                            for a in appels
                        )
                        st.write(f"🧠 **Analyse** → {libelles}")
                    else:
                        st.write("✍️ **Assistant** → rédaction de la réponse")

                if "outils" in evenement:
                    for tm in evenement["outils"].get("messages", []):
                        nom = getattr(tm, "name", "")
                        icone, libelle = OUTIL_META.get(nom, ("🔎", "Vérification"))
                        st.write(f"{icone} **{libelle}** effectuée")

                if "validation" in evenement:
                    j = evenement["validation"].get("journal", [])
                    if j:
                        st.write(f"🛡️ **Superviseur** → {formater_texte_action(j[-1])}")

                if "__interrupt__" in evenement:
                    st.write("⏸️ **Opération sensible** → en attente de l'accord d'un responsable")

            snap_apres = app.get_state(config)
            if snap_apres.interrupts:
                status.update(
                    label="⏸️ En attente de validation du responsable",
                    state="running",
                    expanded=False,
                )
            else:
                status.update(label="✅ Réponse prête", state="complete", expanded=False)
        except Exception as exc:
            status.update(label="❌ Erreur lors de l'appel à l'agent", state="error", expanded=True)
            st.error(
                f"**Erreur d'exécution :** `{exc}`\n\n"
                "Vérifiez votre clé `GROQ_API_KEY` dans `.env` et que l'index ChromaDB "
                "a bien été généré (`uv run indexer.py`)."
            )
            st.stop()


# =====================================================================
# INITIALISATION & LECTURE DE L'ÉTAT DU GRAPHE
# =====================================================================
initialiser_sessions()

config = {"configurable": {"thread_id": st.session_state.thread_id}}

snapshot = app.get_state(config)
etat = snapshot.values
messages_etat = etat.get("messages", [])
journal_etat = etat.get("journal", [])
actions_en_attente = snapshot.interrupts[0].value if snapshot.interrupts else None

commandes_db = charger_commandes()
retours_db = charger_retours()

# =====================================================================
# BARRE LATÉRALE (Sessions, État synthétique, Réglages & Réinitialisation)
# =====================================================================
with st.sidebar:
    st.markdown("## 🛒 Boutique Tech TN")
    st.caption("Service Client Intelligent")

    col_new, col_rst = st.columns(2)
    if col_new.button("➕ Discussion", width="stretch", type="primary", help="Ouvrir une nouvelle conversation cliente"):
        creer_nouvelle_discussion()
        st.rerun()
    if col_rst.button("🔄 Reset tout", width="stretch", help="Réinitialiser les commandes et toutes les discussions"):
        creer_base()
        st.session_state.clear()
        st.toast("Commandes et discussions réinitialisées !", icon="🔄")
        st.rerun()

    # Sélecteur de discussions (multi-threads dans le checkpointer)
    st.markdown("##### 💬 Conversations")
    ids_threads = [t["id"] for t in st.session_state.threads]
    titres_threads = {
        t["id"]: f"{t['titre']} ({t['heure']})" for t in st.session_state.threads
    }
    thread_choisi = st.selectbox(
        "Session active",
        options=ids_threads,
        index=ids_threads.index(st.session_state.thread_id)
        if st.session_state.thread_id in ids_threads
        else 0,
        format_func=lambda tid: titres_threads.get(tid, tid[:8]),
        label_visibility="collapsed",
    )
    if thread_choisi != st.session_state.thread_id:
        st.session_state.thread_id = thread_choisi
        st.rerun()

    if actions_en_attente:
        st.badge("⏸️ Validation requise", color="orange")
    else:
        st.badge("✅ Agent disponible", color="green")

    if journal_etat:
        with st.expander(f"🛡️ Décisions superviseur ({len(journal_etat)})", expanded=True):
            for entree in journal_etat:
                st.markdown(f"- {formater_texte_action(entree)}")

    st.divider()

    # Aperçu express des commandes SQL dans la barre latérale
    st.markdown("##### 📦 Aperçu rapide des commandes")
    for c in commandes_db:
        couleur, libelle = STATUT_BADGES.get(c["statut"], ("gray", c["statut"]))
        with st.container(border=True):
            top_l, top_r = st.columns([1.1, 1.3])
            top_l.markdown(f"**#{c['id']}** · `{c['montant']:.0f} DT`")
            top_r.badge(libelle, color=couleur)
            st.caption(f"{c['produit']} — *{c['client']}*")
            if st.button(
                f"Demander infos #{c['id']}",
                key=f"side_ask_{c['id']}",
                width="stretch",
            ):
                planifier_question(f"Où en est la commande {c['id']} ?")
                st.rerun()

# =====================================================================
# EN-TÊTE PRINCIPAL & BARRE DE NAVIGATION
# =====================================================================
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">🛒 Service Client Intelligent — Boutique en ligne Tunisienne</div>
        <div class="hero-sub">
            Informatique, audio & accessoires • Suivi de commandes en direct,
            vérification des conditions de vente et validation responsable des opérations sensibles.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

nav_col, action_col = st.columns([3.3, 1.2], vertical_alignment="center")
with nav_col:
    st.segmented_control(
        "Navigation",
        options=VUES,
        key="vue_active",
        selection_mode="single",
        required=True,
        label_visibility="collapsed",
        width="stretch",
    )

with action_col:
    sub_a, sub_b = st.columns(2)
    with sub_a:
        with st.popover("⚡ Tester", width="stretch", help="Lancer un scénario type en 1 clic"):
            st.markdown("**Questions types à essayer**")
            for idx, sc in enumerate(SCENARIOS_DEMO):
                if st.button(
                    f"{sc['icone']} {sc['titre']}",
                    key=f"pop_sc_{idx}",
                    width="stretch",
                    help=sc["prompt"],
                ):
                    planifier_question(sc["prompt"])
                    st.rerun()
    with sub_b:
        md_export = exporter_conversation_markdown(
            messages_etat, journal_etat, st.session_state.thread_id
        )
        st.download_button(
            "📥 Export",
            data=md_export,
            file_name=f"conversation_{st.session_state.thread_id[:8]}.md",
            mime="text/markdown",
            width="stretch",
            disabled=not bool(messages_etat),
            help="Télécharger l'historique de la discussion en Markdown",
        )

# =====================================================================
# VUE 1 : 💬 SERVICE CLIENT (CHAT + TRACE OUTILS + VALIDATION HUMAINE)
# =====================================================================
envoi_au_graphe = None

if st.session_state.vue_active == "💬 Service client":
    # Écran d'accueil interactif lorsque la discussion est vide
    if not messages_etat and not st.session_state.prompt_en_attente:
        st.markdown("#### 👋 Bienvenue ! Choisissez un scénario de démonstration ou posez votre question")
        st.caption(
            "Cliquez sur une carte ci-dessous pour envoyer directement la demande à l'agent sans copier-coller :"
        )
        lignes_cartes = [SCENARIOS_DEMO[:3], SCENARIOS_DEMO[3:]]
        for ligne in lignes_cartes:
            cols = st.columns(3)
            for col, sc in zip(cols, ligne):
                with col:
                    with st.container(border=True):
                        h1, h2 = st.columns([1.5, 1.2])
                        h1.markdown(f"**{sc['icone']} {sc['titre']}**")
                        h2.badge(sc["badge"], color=sc["couleur"])
                        st.caption(sc["desc"])
                        if st.button(
                            "Essayer ce cas →",
                            key=f"hero_sc_{sc['titre']}",
                            width="stretch",
                        ):
                            planifier_question(sc["prompt"])
                            st.rerun()

    # Affichage structuré de l'historique lu depuis `app.get_state(config)`
    tours = grouper_tours_conversation(messages_etat)
    for tour in tours:
        if tour["role"] == "user":
            with st.chat_message("user", avatar="👤"):
                st.markdown(tour["texte"])

        elif tour["role"] == "assistant":
            with st.chat_message("assistant", avatar="🤖"):
                resultats_outils = [
                    o["resultat"] for o in tour.get("outils", []) if o.get("resultat")
                ]
                if resultats_outils:
                    with st.expander("🔍 Informations consultées", expanded=False):
                        for res in resultats_outils:
                            st.caption(res)
                st.markdown(tour["texte"])

        elif tour["role"] == "pending_tools":
            resultats_outils = [
                o["resultat"] for o in tour.get("outils", []) if o.get("resultat")
            ]
            with st.chat_message("assistant", avatar="🤖"):
                if resultats_outils:
                    with st.expander("🔍 Informations consultées", expanded=False):
                        for res in resultats_outils:
                            st.caption(res)
                st.caption("*⏸️ L'assistant attend la décision d'un superviseur pour poursuivre…*")

    # Carte enrichie de validation humaine lorsque le graphe est interrompu (`interrupt`)
    if actions_en_attente:
        dernier_msg = messages_etat[-1] if messages_etat else None
        appels_sensibles = getattr(dernier_msg, "tool_calls", []) if dernier_msg else []

        st.markdown(
            """
            <div class="approval-card">
                <h4 style="margin:0 0 0.35rem 0;">🛡️ Validation responsable requise</h4>
                <div style="font-size:0.9rem; opacity:0.88;">
                    Une opération sensible nécessite l'accord d'un superviseur avant d'être enregistrée.
                    Vérifiez le récapitulatif de la commande ci-dessous :
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if appels_sensibles:
            for tc in appels_sensibles:
                nom_outil = tc.get("name", "")
                args_outil = tc.get("args", {})
                num_cmd = args_outil.get("numero")
                infos_cmd = obtenir_commande(int(num_cmd)) if num_cmd is not None else None

                if nom_outil == "annuler_commande":
                    titre_action = f"❌ Demande d'annulation — Commande #{num_cmd}"
                elif nom_outil == "creer_retour":
                    titre_action = f"↩️ Demande de retour — Commande #{num_cmd}"
                else:
                    icone, libelle_outil = OUTIL_META.get(nom_outil, ("⚠️", "Opération"))
                    titre_action = f"{icone} {libelle_outil}"

                with st.container(border=True):
                    st.markdown(f"##### {titre_action}")
                    if "motif" in args_outil and args_outil["motif"]:
                        st.markdown(f"**Motif du client :** *{args_outil['motif']}*")

                    if infos_cmd:
                        coul, badge_txt = STATUT_BADGES.get(
                            infos_cmd["statut"], ("gray", infos_cmd["statut"])
                        )
                        c_left, c_right = st.columns([1.4, 1.6])
                        with c_left:
                            st.markdown(
                                f"- **Produit :** {infos_cmd['produit']}\n"
                                f"- **Client :** {infos_cmd['client']}\n"
                                f"- **Montant :** `{infos_cmd['montant']:.3f} DT`"
                            )
                        with c_right:
                            st.badge(badge_txt, color=coul)
                            if infos_cmd["date_livraison"]:
                                j = infos_cmd["jours_depuis_livraison"]
                                conformite = "✅ ≤ 14 jours (éligible)" if j <= 14 else "⚠️ > 14 jours (hors délai)"
                                st.markdown(
                                    f"- **Livraison :** {infos_cmd['date_livraison']} "
                                    f"(il y a **{j} j** — {conformite})"
                                )
                            elif nom_outil == "annuler_commande":
                                ok_annul = (
                                    "✅ Commande en préparation (annulation autorisée)"
                                    if infos_cmd["statut"] == "en préparation"
                                    else "⚠️ Statut non annulable"
                                )
                                st.markdown(f"- **Conformité :** {ok_annul}")
        else:
            st.markdown("\n".join(f"- {formater_texte_action(str(a))}" for a in actions_en_attente))

        b_oui, b_non = st.columns(2)
        if b_oui.button("✅ Valider et exécuter l'action", type="primary", width="stretch"):
            envoi_au_graphe = Command(resume="oui")
        if b_non.button("❌ Refuser l'action", width="stretch"):
            envoi_au_graphe = Command(resume="non")

    # Barre de saisie client (désactivée si le graphe attend une décision superviseur)
    placeholder_chat = (
        "Validation superviseur en attente ci-dessus…"
        if actions_en_attente
        else "Posez votre question (ex. délais de livraison, suivi commande 1002, retour…)"
    )
    question_saisie = st.chat_input(placeholder_chat, disabled=bool(actions_en_attente))

    # Question issue soit d'un bouton rapide (1 clic), soit du champ de saisie
    question_finale = st.session_state.prompt_en_attente or question_saisie
    if question_finale and not actions_en_attente:
        st.session_state.prompt_en_attente = None
        mettre_a_jour_titre_thread(st.session_state.thread_id, question_finale)
        with st.chat_message("user", avatar="👤"):
            st.markdown(question_finale)
        envoi_au_graphe = {"messages": [HumanMessage(question_finale)]}

# =====================================================================
# VUE 2 : 📦 COMMANDES INTERACTIVES
# =====================================================================
elif st.session_state.vue_active == "📦 Commandes":
    # Indicateurs clés
    total_cmd = len(commandes_db)
    ca_actif = sum(c["montant"] for c in commandes_db if c["statut"] != "annulée")
    nb_livrees = sum(1 for c in commandes_db if c["statut"] == "livrée")
    nb_retours = len(retours_db)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Commandes totales", total_cmd)
    k2.metric("Montant actif (TTC)", f"{ca_actif:.2f} DT")
    k3.metric("Commandes livrées", nb_livrees)
    k4.metric("Demandes de retour", nb_retours)

    bar_f, bar_btn = st.columns([3, 1.2], vertical_alignment="bottom")
    with bar_f:
        filtre_statuts = st.pills(
            "Filtrer par statut",
            options=["Tous", *STATUT_BADGES.keys()],
            default="Tous",
        )
    with bar_btn:
        if st.button("🔄 Réinitialiser les commandes", width="stretch"):
            creer_base()
            st.toast("Les 4 commandes de démonstration ont été restaurées.", icon="✅")
            st.rerun()

    st.markdown("#### 📋 Liste des commandes & actions directes vers l'assistant")
    commandes_filtrees = [
        c
        for c in commandes_db
        if not filtre_statuts or filtre_statuts == "Tous" or c["statut"] == filtre_statuts
    ]

    for cmd in commandes_filtrees:
        couleur, libelle = STATUT_BADGES.get(cmd["statut"], ("gray", cmd["statut"]))
        with st.container(border=True):
            c_info, c_stat, c_act = st.columns([2.2, 1.3, 2.2], vertical_alignment="center")
            with c_info:
                st.markdown(f"##### Commande #{cmd['id']} — {cmd['produit']}")
                st.markdown(
                    f"<span class='order-meta'>👤 <b>{cmd['client']}</b> • 💰 <b>{cmd['montant']:.3f} DT</b></span>",
                    unsafe_allow_html=True,
                )
            with c_stat:
                st.badge(libelle, color=couleur)
                if cmd["date_livraison"]:
                    j = cmd["jours_depuis_livraison"]
                    note_delai = "éligible ≤14j" if j <= 14 else "hors délai >14j"
                    st.caption(f"📅 Livrée le {cmd['date_livraison']} (J+{j} • {note_delai})")
                else:
                    st.caption("📅 Pas encore livrée")

            with c_act:
                a1, a2, a3 = st.columns(3)
                if a1.button("🔍 Suivre", key=f"sql_track_{cmd['id']}", width="stretch"):
                    planifier_question(f"Où en est la commande {cmd['id']} ?")
                    st.rerun()
                if a2.button("❌ Annuler", key=f"sql_cancel_{cmd['id']}", width="stretch"):
                    planifier_question(f"Je souhaite annuler ma commande {cmd['id']}.")
                    st.rerun()
                with a3.popover("↩️ Retour", width="stretch"):
                    st.markdown(f"**Retour commande #{cmd['id']}**")
                    motif = st.selectbox(
                        "Motif",
                        options=[
                            "le produit est défectueux et ne s'allume plus",
                            "le produit ne me plaît plus (changement d'avis)",
                            "il manque un câble dans la boîte",
                        ],
                        key=f"motif_sel_{cmd['id']}",
                    )
                    if st.button(
                        "Envoyer à l'agent",
                        key=f"sql_ret_{cmd['id']}",
                        type="primary",
                        width="stretch",
                    ):
                        planifier_question(
                            f"Je veux retourner la commande {cmd['id']} car {motif}."
                        )
                        st.rerun()

    col_ret, col_add = st.columns([1.3, 1.2])
    with col_ret:
        st.markdown("#### ↩️ Demandes de retour enregistrées")
        if retours_db:
            st.dataframe(retours_db, width="stretch", hide_index=True)
        else:
            st.info("Aucun retour enregistré pour le moment.")

    with col_add:
        st.markdown("#### ➕ Créer une commande de test")
        with st.form("form_ajout_commande", clear_on_submit=True):
            f_client = st.text_input("Nom du client", placeholder="Ex. Nadia Gharbi")
            f_prod = st.text_input("Produit", placeholder="Ex. Webcam HD 1080p")
            fc1, fc2 = st.columns(2)
            f_montant = fc1.number_input("Montant (DT)", min_value=5.0, value=145.0, step=5.0)
            f_statut = fc2.selectbox(
                "Statut initial",
                options=["en préparation", "expédiée", "livrée"],
            )
            f_jours = st.slider(
                "Jours écoulés depuis livraison (si 'livrée')",
                min_value=0,
                max_value=45,
                value=5,
                help="Permet de tester la limite des 14 jours de retour (Article 6).",
            )
            if st.form_submit_button("Ajouter la commande", type="primary", width="stretch"):
                nom_c = f_client.strip() or "Client Démo"
                nom_p = f_prod.strip() or "Support PC portable"
                nouvel_id = ajouter_commande_test(nom_c, nom_p, f_montant, f_statut, f_jours)
                st.toast(f"Commande #{nouvel_id} créée avec succès !", icon="📦")
                st.rerun()

# =====================================================================
# VUE 3 : 📜 POLITIQUE DE LA BOUTIQUE (CGV)
# =====================================================================
elif st.session_state.vue_active == "📜 Politique":
    st.markdown("#### 📌 Récapitulatif des règles essentielles (CGV)")
    for rangee in (REGLES_SYNTHESE[:3], REGLES_SYNTHESE[3:]):
        cols = st.columns(3)
        for col, (titre_r, texte_r) in zip(cols, rangee):
            with col:
                st.markdown(
                    f"<div class='rule-card'><b>{titre_r}</b><br>"
                    f"<span style='font-size:0.9rem; opacity:0.88;'>{texte_r}</span></div>",
                    unsafe_allow_html=True,
                )

    st.write("")
    col_rag, col_pdf = st.columns([1.15, 1.35])

    with col_rag:
        st.markdown("#### 🔎 Rechercher dans le règlement")
        st.caption(
            "Posez un mot-clé ou une question pour retrouver immédiatement les articles correspondants :"
        )
        req_rag = st.text_input(
            "Rechercher un point du règlement",
            placeholder="Ex. Qui paie les frais de retour si le produit est cassé ?",
        )
        if req_rag:
            try:
                resultats = vector_store.similarity_search(req_rag, k=2)
                if not resultats:
                    st.warning("Aucun extrait trouvé.")
                for idx, doc in enumerate(resultats, start=1):
                    p = doc.metadata.get("page", 0) + 1
                    with st.container(border=True):
                        st.markdown(f"**Extrait #{idx}** — 📄 *Page {p}*")
                        st.caption(doc.page_content)
            except Exception as exc:
                st.error(f"Erreur lors de la recherche : `{exc}`")

    with col_pdf:
        st.markdown("#### 📖 Document intégral (`politique_boutique.pdf`)")
        pages = charger_pages_politique()
        if pages:
            num_p = st.slider("Feuilleter les pages du PDF", 1, len(pages), 1)
            with st.container(border=True):
                st.markdown(f"**Page {num_p} / {len(pages)}**")
                st.text(pages[num_p - 1]["texte"])
        else:
            st.warning(f"Fichier `{FICHIER_PDF}` introuvable dans le dossier du projet.")

# =====================================================================
# EXÉCUTION DU GRAPHE (QUESTION CLIENT OU DÉCISION SUPERVISEUR)
# =====================================================================
if envoi_au_graphe is not None:
    # Toujours reprendre sur la tête du thread courant
    config_exec = {"configurable": {"thread_id": st.session_state.thread_id}}
    executer_graphe_avec_suivi(envoi_au_graphe, config_exec)
    st.rerun()
