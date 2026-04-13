import os
import threading
import json
from datetime import datetime, timezone
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sim.rag_knowledge_base import RAGKnowledgeBase
from sim.state_manager import StateManager
from sim.adaptive_verifier import (
    VERDICT_REJECTED, REASON_CHAIN_VALID
)

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


class SOCPipeline:
    """
    Agentic SOC investigation pipeline for Project 5.

    Triggered on every REJECTED verdict.
    Runs asynchronously in background threads so high-throughput
    chain generation is not blocked by LLM calls.

    Four agents in sequence:
    Agent 1 — Evidence Collector: extracts structured evidence
    Agent 2 — CVE Matcher: queries Pinecone RAG
    Agent 3 — Hypothesis Generator: forms threat hypothesis
    Agent 4 — Recommendation Engine: produces remediation steps

    Key difference from Project 4:
    The SOC pipeline in Project 5 feeds its findings back to the
    Threshold Manager — it doesn't just investigate, it recommends
    threshold adjustments based on dominant attack patterns.
    """

    def __init__(
        self,
        knowledge_base: RAGKnowledgeBase,
        state_manager: StateManager,
        max_workers: int = 3
    ):
        self.kb = knowledge_base
        self.state = state_manager
        self.max_workers = max_workers
        self._semaphore = threading.Semaphore(max_workers)
        self._investigations = []

        self.llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=0.2
        )

        self._build_chains()

    def _build_chains(self) -> None:
        """Build LangChain prompt chains for Agents 3 and 4."""

        hypothesis_prompt = PromptTemplate(
            input_variables=[
                "transaction_id", "reason_code", "chain_type",
                "chain_evaluation", "scope_evaluation", "cve_context"
            ],
            template="""You are a SOC analyst investigating a delegation
chain attack in an agentic payment network.

Transaction ID: {transaction_id}
Rejection reason: {reason_code}
Chain type: {chain_type}
Chain evaluation: {chain_evaluation}
Scope evaluation: {scope_evaluation}

Relevant threat intelligence:
{cve_context}

Provide:
1. A concise threat hypothesis (2-3 sentences)
2. Attack type: credential_forgery / credential_replay /
   identity_spoofing / scope_manipulation / limit_bypass /
   timing_attack / misconfiguration / unknown
3. Confidence as decimal 0.0-1.0

Format:
HYPOTHESIS: <hypothesis>
ATTACK_TYPE: <type>
CONFIDENCE: <decimal>"""
        )

        recommendation_prompt = PromptTemplate(
            input_variables=[
                "hypothesis", "attack_type",
                "reason_code", "cve_context"
            ],
            template="""You are a SOC analyst generating remediation
recommendations for a delegation chain attack.

Hypothesis: {hypothesis}
Attack type: {attack_type}
Rejection reason: {reason_code}
CVE context: {cve_context}

Generate exactly 4 specific remediation recommendations.

Format:
REC1: <recommendation>
REC2: <recommendation>
REC3: <recommendation>
REC4: <recommendation>"""
        )

        self._hypothesis_chain = (
            hypothesis_prompt | self.llm | StrOutputParser()
        )
        self._recommendation_chain = (
            recommendation_prompt | self.llm | StrOutputParser()
        )

    def process(self, verdict: dict) -> None:
        """
        Trigger SOC investigation for a rejected verdict.
        Runs in background thread — non-blocking.

        Args:
            verdict — verdict dict from AdaptiveVerifier
        """
        if verdict.get("decision") != VERDICT_REJECTED:
            return

        thread = threading.Thread(
            target=self._investigate,
            args=(verdict,),
            daemon=True
        )
        thread.start()

    def _investigate(self, verdict: dict) -> None:
        """
        Run full 4-agent investigation pipeline.
        Semaphore limits concurrent Gemini calls.
        """
        with self._semaphore:
            try:
                # Agent 1 — Evidence collection
                evidence = self._collect_evidence(verdict)

                # Agent 2 — CVE matching
                cve_context, cve_matches = self._match_cves(evidence)

                # Agent 3 — Hypothesis generation
                hypothesis_result = self._generate_hypothesis(
                    evidence, cve_context
                )

                # Agent 4 — Recommendations
                recommendations = self._generate_recommendations(
                    hypothesis_result, evidence, cve_context
                )

                # ACR scoring
                acr_score = self._compute_acr(
                    evidence, cve_matches, hypothesis_result
                )

                # Store investigation result
                investigation = {
                    "transaction_id": verdict.get("transaction_id"),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "reason_code": verdict.get("reason_code"),
                    "chain_type": verdict.get("strategy", "unknown"),
                    "hypothesis": hypothesis_result.get("hypothesis"),
                    "attack_type": hypothesis_result.get("attack_type"),
                    "confidence": hypothesis_result.get("confidence", 0.0),
                    "recommendations": recommendations,
                    "cve_matches": cve_matches,
                    "acr_score": acr_score,
                    "acr_soc": acr_score.get("acr_soc", 0.0),
                    "classification": acr_score.get("classification"),
                    "requires_human_review": acr_score.get(
                        "requires_human_review", False
                    )
                }

                self._investigations.append(investigation)
                if len(self._investigations) > 100:
                    self._investigations.pop(0)

            except Exception as e:
                print(f"[soc_pipeline] Investigation error: {e}")

    def _collect_evidence(self, verdict: dict) -> dict:
        """Agent 1 — Extract structured evidence from verdict."""
        return {
            "transaction_id": verdict.get("transaction_id"),
            "reason_code": verdict.get("reason_code"),
            "chain_type": verdict.get("strategy", "unknown"),
            "chain_evaluation": str(
                verdict.get("chain_evaluation", [])
            ),
            "scope_evaluation": str(
                verdict.get("scope_evaluation", {})
            ),
            "processing_time_ms": verdict.get("processing_time_ms", 0)
        }

    def _match_cves(self, evidence: dict) -> tuple:
        """Agent 2 — Query Pinecone RAG for relevant CVEs."""
        query = (
            f"{evidence['reason_code']} "
            f"{evidence['chain_type']} "
            f"delegation chain attack"
        )
        results = self.kb.query_with_scores(
            query,
            top_k=3
        )

        cve_context = ""
        cve_matches = []

        for doc, score in results:
            cve_context += f"\n{doc.page_content}\n"
            cve_matches.append({
                "id": doc.metadata.get("id", doc.metadata.get("cve_id", "unknown")),
                "source": doc.metadata.get("source", "unknown"),
                "severity": doc.metadata.get("severity", "unknown"),
                "relevance_score": round(float(score), 4)
            })

        return cve_context, cve_matches

    def _generate_hypothesis(
        self,
        evidence: dict,
        cve_context: str
    ) -> dict:
        """Agent 3 — Generate threat hypothesis using Gemini."""
        try:
            response = self._hypothesis_chain.invoke({
                "transaction_id": evidence["transaction_id"],
                "reason_code": evidence["reason_code"],
                "chain_type": evidence["chain_type"],
                "chain_evaluation": evidence["chain_evaluation"],
                "scope_evaluation": evidence["scope_evaluation"],
                "cve_context": cve_context
            })

            hypothesis = ""
            attack_type = "unknown"
            confidence = 0.5

            for line in response.split("\n"):
                if line.startswith("HYPOTHESIS:"):
                    hypothesis = line.replace("HYPOTHESIS:", "").strip()
                elif line.startswith("ATTACK_TYPE:"):
                    attack_type = line.replace("ATTACK_TYPE:", "").strip()
                elif line.startswith("CONFIDENCE:"):
                    try:
                        confidence = float(
                            line.replace("CONFIDENCE:", "").strip()
                        )
                    except ValueError:
                        confidence = 0.5

            return {
                "hypothesis": hypothesis,
                "attack_type": attack_type,
                "confidence": confidence
            }

        except Exception as e:
            print(f"[soc_pipeline] Hypothesis error: {e}")
            return {
                "hypothesis": "Investigation failed",
                "attack_type": "unknown",
                "confidence": 0.0
            }

    def _generate_recommendations(
        self,
        hypothesis_result: dict,
        evidence: dict,
        cve_context: str
    ) -> list:
        """Agent 4 — Generate remediation recommendations."""
        try:
            response = self._recommendation_chain.invoke({
                "hypothesis": hypothesis_result.get("hypothesis", ""),
                "attack_type": hypothesis_result.get("attack_type", ""),
                "reason_code": evidence["reason_code"],
                "cve_context": cve_context
            })

            recommendations = []
            for line in response.split("\n"):
                for prefix in ["REC1:", "REC2:", "REC3:", "REC4:"]:
                    if line.startswith(prefix):
                        rec = line.replace(prefix, "").strip()
                        if rec:
                            recommendations.append(rec)

            return recommendations[:4]

        except Exception as e:
            print(f"[soc_pipeline] Recommendation error: {e}")
            return []

    def _compute_acr(
        self,
        evidence: dict,
        cve_matches: list,
        hypothesis_result: dict
    ) -> dict:
        """
        Compute ACR-SOC confidence score.
        Consistent with Project 2's ACR framework.

        Components:
        ACR-Evidence  (0.40 weight) — evidence completeness
        ACR-CVE       (0.35 weight) — CVE match relevance
        ACR-Hypothesis (0.25 weight) — LLM confidence
        """
        # ACR-Evidence — based on how many evidence fields are populated
        evidence_fields = [
            evidence.get("reason_code"),
            evidence.get("chain_type"),
            evidence.get("chain_evaluation"),
            evidence.get("scope_evaluation")
        ]
        acr_evidence = sum(
            1 for f in evidence_fields if f and f != "{}" and f != "[]"
        ) / len(evidence_fields)

        # ACR-CVE — mean relevance score of top matches
        if cve_matches:
            acr_cve = sum(
                m["relevance_score"] for m in cve_matches
            ) / len(cve_matches)
        else:
            acr_cve = 0.0

        # ACR-Hypothesis — LLM self-assessed confidence
        acr_hypothesis = hypothesis_result.get("confidence", 0.0)

        # Weighted composite
        acr_soc = (
            0.40 * acr_evidence +
            0.35 * acr_cve +
            0.25 * acr_hypothesis
        )

        # Classification
        if acr_soc >= 0.85:
            classification = "Exceptional"
        elif acr_soc >= 0.70:
            classification = "High Confidence"
        elif acr_soc >= 0.55:
            classification = "Moderate"
        elif acr_soc >= 0.40:
            classification = "Low"
        else:
            classification = "Poor"

        return {
            "acr_evidence": round(acr_evidence, 4),
            "acr_cve": round(acr_cve, 4),
            "acr_hypothesis": round(acr_hypothesis, 4),
            "acr_soc": round(acr_soc, 4),
            "classification": classification,
            "requires_human_review": acr_soc < 0.55
        }

    def get_investigations(self) -> list:
        """Return recent investigations for dashboard."""
        return self._investigations.copy()

    def reset(self) -> None:
        """Clear investigations on simulation reset."""
        self._investigations.clear()