import os
import json
import requests
from datetime import datetime, timezone
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_experimental.text_splitter import SemanticChunker
from pinecone import Pinecone

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "card-fraud-simulation")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
NVD_API_KEY = os.getenv("NVD_API_KEY")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# MITRE ATT&CK and CAPEC URLs
MITRE_ATTACK_URL = (
    "https://raw.githubusercontent.com/mitre/cti/master/"
    "enterprise-attack/enterprise-attack.json"
)
CAPEC_URL = (
    "https://raw.githubusercontent.com/mitre/cti/master/"
    "capec/2.1/stix/capec.json"
)
NVD_BASE_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"

# Keywords for filtering relevant entries
RELEVANCE_KEYWORDS = [
    "credential", "authentication", "authorization", "token",
    "identity", "delegation", "payment", "financial", "access control",
    "privilege", "impersonation", "replay", "forgery", "signature",
    "certificate", "key", "trust", "agent", "scope"
]

# NVD search keywords
NVD_KEYWORDS = [
    "authentication bypass",
    "credential forgery",
    "token replay",
    "privilege escalation payment",
    "identity spoofing"
]


class RAGKnowledgeBase:
    """
    Builds and manages the RAG knowledge base for Project 5.

    Key difference from Project 4:
    - Uses semantic chunking (LangChain SemanticChunker) instead of
      whole-document embedding. Documents are split at meaning boundaries
      producing conceptually coherent chunks rather than arbitrary
      token-count splits.
    - Same four sources as Project 4: DCVE library, MITRE ATT&CK,
      MITRE CAPEC, NIST NVD CVEs.
    - Same embeddings: HuggingFace all-MiniLM-L6-v2 (384 dimensions)
    - Same vector store: Pinecone

    Why semantic chunking over fixed-token:
    MITRE ATT&CK technique descriptions contain multi-step procedures
    where each step is semantically distinct. Fixed-token chunking splits
    these arbitrarily — semantic chunking keeps each step as its own
    retrievable unit, producing more precise RAG matches for multi-step
    attack patterns.
    """

    def __init__(
        self,
        cve_library_path: str = "data/cve_library.json"
    ):
        self.cve_library_path = cve_library_path
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )
        self.chunker = SemanticChunker(
            embeddings=self.embeddings,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=95
        )
        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        self.index = self.pc.Index(PINECONE_INDEX_NAME)
        self.vector_store = None
        self._documents_loaded = 0

    def build(self) -> None:
        """
        Build the knowledge base from all four sources.
        Chunks documents semantically before embedding.
        Upserts into Pinecone.
        """
        print("[rag_knowledge_base] Building knowledge base...")
        all_documents = []

        # Source 1 — DCVE library
        dcve_docs = self._load_dcve_library()
        all_documents.extend(dcve_docs)
        print(f"[rag_knowledge_base] DCVE library: "
              f"{len(dcve_docs)} chunks loaded")

        # Source 2 — MITRE ATT&CK
        attack_docs = self._fetch_mitre_attack()
        all_documents.extend(attack_docs)
        print(f"[rag_knowledge_base] MITRE ATT&CK: "
              f"{len(attack_docs)} chunks loaded")

        # Source 3 — MITRE CAPEC
        print(f"[rag_knowledge_base] MITRE CAPEC: skipped")

        # Source 4 — NVD CVEs
        nvd_docs = self._fetch_nvd_cves()
        all_documents.extend(nvd_docs)
        print(f"[rag_knowledge_base] NVD CVEs: "
              f"{len(nvd_docs)} chunks loaded")

        if not all_documents:
            print("[rag_knowledge_base] WARNING — no documents loaded")
            return

        print(
                f"\n[rag_knowledge_base] Embedding and upserting "
                f"{len(all_documents)} chunks into Pinecone "
                f"(batch size 50)...")

        BATCH_SIZE = 50
        for i in range(0, len(all_documents), BATCH_SIZE):
            batch = all_documents[i:i + BATCH_SIZE]
            if i == 0:
                self.vector_store = PineconeVectorStore.from_documents(
                    documents=batch,
                    embedding=self.embeddings,
                    index_name=PINECONE_INDEX_NAME
                )
            else:
                self.vector_store.add_documents(batch)
            print(f"[rag_knowledge_base] Upserted {min(i + BATCH_SIZE, len(all_documents))}/{len(all_documents)} chunks...")
            

        self._documents_loaded = len(all_documents)
        print(f"[rag_knowledge_base] Knowledge base ready — "
              f"{self._documents_loaded} chunks indexed")

    def query(
        self,
        query_text: str,
        reason_code: str = None,
        top_k: int = 3
    ) -> list:
        """
        Query the knowledge base for relevant threat intelligence.
        Optionally filter by reason_code metadata for precision.

        Args:
            query_text  — semantic search query
            reason_code — optional filter to restrict results
            top_k       — number of results to return

        Returns:
            List of relevant Document objects
        """
        if not self.vector_store:
            return []

        try:
            if reason_code:
                results = self.vector_store.similarity_search(
                    query_text,
                    k=top_k,
                    filter={"reason_codes": {"$in": [reason_code]}}
                )
                if not results:
                    results = self.vector_store.similarity_search(
                        query_text, k=top_k
                    )
            else:
                results = self.vector_store.similarity_search(
                    query_text, k=top_k
                )
            return results
        except Exception as e:
            print(f"[rag_knowledge_base] Query error: {e}")
            return []

    def query_with_scores(
        self,
        query_text: str,
        top_k: int = 3
    ) -> list:
        """
        Query with relevance scores for ACR-CVE scoring.

        Returns:
            List of (Document, score) tuples
        """
        if not self.vector_store:
            return []
        try:
            return self.vector_store.similarity_search_with_score(
                query_text, k=top_k
            )
        except Exception as e:
            print(f"[rag_knowledge_base] Score query error: {e}")
            return []

    # ── Document loaders ────────────────────────────────────────────────

    def _load_dcve_library(self) -> list:
        """
        Load synthetic DCVE library and chunk semantically.
        Each DCVE entry is converted to a rich text document
        before chunking — preserving all fields as retrievable text.
        """
        try:
            with open(self.cve_library_path, "r") as f:
                library = json.load(f)

            documents = []
            for entry in library.get("entries", []):
                # Build rich text representation for semantic chunking
                text = (
                    f"Vulnerability: {entry.get('id')} — "
                    f"{entry.get('name')}\n"
                    f"Severity: {entry.get('severity')} "
                    f"(CVSS {entry.get('cvss_score')})\n"
                    f"Attack Type: {entry.get('attack_type')}\n"
                    f"Description: {entry.get('description')}\n"
                    f"Attack Pattern: {entry.get('attack_pattern')}\n"
                    f"Indicators: "
                    f"{'. '.join(entry.get('indicators_of_compromise', []))}\n"
                    f"Remediation: "
                    f"{'. '.join(entry.get('remediation', []))}"
                )

                chunks = self.chunker.create_documents([text])
                for chunk in chunks:
                    chunk.metadata = {
                        "source": "DCVE",
                        "id": entry.get("id"),
                        "severity": entry.get("severity"),
                        "cvss_score": entry.get("cvss_score"),
                        "reason_codes": entry.get("reason_codes", []),
                        "attack_type": entry.get("attack_type")
                    }
                documents.extend(chunks)

            return documents

        except Exception as e:
            print(f"[rag_knowledge_base] DCVE library error: {e}")
            return []

    def _fetch_mitre_attack(self) -> list:
        """
        Fetch MITRE ATT&CK enterprise techniques.
        Filter by relevance keywords.
        Chunk semantically.
        """
        try:
            response = requests.get(MITRE_ATTACK_URL, timeout=30)
            response.raise_for_status()
            data = response.json()

            documents = []
            for obj in data.get("objects", []):
                if obj.get("type") != "attack-pattern":
                    continue
                if obj.get("revoked") or obj.get("deprecated"):
                    continue

                name = obj.get("name", "")
                description = obj.get("description", "")

                if not self._is_relevant(name + " " + description):
                    continue

                tactic = ""
                for phase in obj.get("kill_chain_phases", []):
                    if phase.get("kill_chain_name") == "mitre-attack":
                        tactic = phase.get("phase_name", "")
                        break

                text = (
                    f"MITRE ATT&CK Technique: {name}\n"
                    f"Tactic: {tactic}\n"
                    f"Description: {description[:1000]}"
                )

                chunks = self.chunker.create_documents([text])
                for chunk in chunks:
                    chunk.metadata = {
                        "source": "MITRE_ATTACK",
                        "name": name,
                        "tactic": tactic,
                        "technique_id": obj.get("external_references", [{}])[0]
                        .get("external_id", "")
                    }
                documents.extend(chunks)

            return documents

        except Exception as e:
            print(f"[rag_knowledge_base] MITRE ATT&CK error: {e}")
            return []

    def _fetch_capec(self) -> list:
        """
        Fetch MITRE CAPEC attack patterns.
        Filter by relevance keywords.
        Chunk semantically.
        """
        try:
            response = requests.get(CAPEC_URL, timeout=30)
            response.raise_for_status()
            data = response.json()

            documents = []
            for obj in data.get("objects", []):
                if obj.get("type") != "attack-pattern":
                    continue

                name = obj.get("name", "")
                description = obj.get("description", "")

                if not self._is_relevant(name + " " + description):
                    continue

                text = (
                    f"CAPEC Attack Pattern: {name}\n"
                    f"Description: {description[:1000]}"
                )

                chunks = self.chunker.create_documents([text])
                for chunk in chunks:
                    chunk.metadata = {
                        "source": "CAPEC",
                        "name": name,
                        "capec_id": obj.get("external_references", [{}])[0]
                        .get("external_id", "")
                    }
                documents.extend(chunks)

            return documents

        except Exception as e:
            print(f"[rag_knowledge_base] CAPEC error: {e}")
            return []

    def _fetch_nvd_cves(self) -> list:
        """
        Fetch NVD CVEs using targeted keyword searches.
        Chunk semantically.
        """
        documents = []
        seen_ids = set()

        headers = {}
        if NVD_API_KEY:
            headers["apiKey"] = NVD_API_KEY

        for keyword in NVD_KEYWORDS:
            try:
                params = {
                    "keywordSearch": keyword,
                    "resultsPerPage": 10
                }
                response = requests.get(
                    NVD_BASE_URL,
                    params=params,
                    headers=headers,
                    timeout=30
                )
                response.raise_for_status()
                data = response.json()

                for vuln in data.get("vulnerabilities", []):
                    cve = vuln.get("cve", {})
                    cve_id = cve.get("id", "")

                    if cve_id in seen_ids:
                        continue
                    seen_ids.add(cve_id)

                    descriptions = cve.get("descriptions", [])
                    description = next(
                        (d["value"] for d in descriptions
                         if d.get("lang") == "en"),
                        ""
                    )

                    metrics = cve.get("metrics", {})
                    cvss_score = 0.0
                    for metric_key in ["cvssMetricV31", "cvssMetricV30",
                                       "cvssMetricV2"]:
                        metrics_list = metrics.get(metric_key, [])
                        if metrics_list:
                            cvss_score = (
                                metrics_list[0]
                                .get("cvssData", {})
                                .get("baseScore", 0.0)
                            )
                            break

                    text = (
                        f"CVE: {cve_id}\n"
                        f"CVSS Score: {cvss_score}\n"
                        f"Description: {description[:800]}"
                    )

                    chunks = self.chunker.create_documents([text])
                    for chunk in chunks:
                        chunk.metadata = {
                            "source": "NVD",
                            "cve_id": cve_id,
                            "cvss_score": cvss_score,
                            "keyword": keyword
                        }
                    documents.extend(chunks)

            except Exception as e:
                print(f"[rag_knowledge_base] NVD error ({keyword}): {e}")

        return documents

    def _is_relevant(self, text: str) -> bool:
        """
        Check if a document is relevant to agentic payment threats.
        Returns True if any relevance keyword appears in the text.
        """
        text_lower = text.lower()
        return any(kw in text_lower for kw in RELEVANCE_KEYWORDS)

    def get_stats(self) -> dict:
        """Return knowledge base statistics."""
        return {
            "documents_loaded": self._documents_loaded,
            "index_name": PINECONE_INDEX_NAME,
            "embedding_model": EMBEDDING_MODEL,
            "chunking_strategy": "semantic",
            "sources": ["DCVE", "MITRE_ATTACK", "CAPEC", "NVD"]
        }


if __name__ == "__main__":
    print("[test] Building RAG knowledge base...")
    kb = RAGKnowledgeBase()
    kb.build()

    print(f"\n[test] Stats: {kb.get_stats()}")

    print("\n[test] Querying for credential replay threats...")
    results = kb.query(
        "credential replay attack expired token reuse",
        reason_code="CREDENTIAL_EXPIRED",
        top_k=3
    )
    for i, doc in enumerate(results):
        print(f"\n  Result {i+1}:")
        print(f"  Source : {doc.metadata.get('source')}")
        print(f"  Content: {doc.page_content[:150]}...")

    print("\n[test] Querying with scores...")
    scored = kb.query_with_scores(
        "chain substitution signature forgery",
        top_k=3
    )
    for doc, score in scored:
        print(f"  Score: {score:.4f} | "
              f"Source: {doc.metadata.get('source')} | "
              f"{doc.page_content[:80]}...")