import sys
import os
import uvicorn

ROOT = os.getcwd()
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sim.key_manager import RootAuthority
from sim.credential_issuer import PerAgentCredentialIssuer
from sim.agent_registry import AgentRegistry
from sim.chain_generator import ChainGenerator
from sim.adaptive_verifier import AdaptiveVerifier
from sim.threshold_manager import ThresholdManager
from sim.rl_engine import RLEngine
from sim.state_manager import StateManager
from sim.rag_knowledge_base import RAGKnowledgeBase
from sim.soc_pipeline import SOCPipeline
from sim.websocket_server import WebSocketServer
from sim.transaction_queue import TransactionQueue


def main():
    print("\n" + "=" * 60)
    print("  CARD-FRAUD-SIMULATION")
    print("  Adversarial RL Simulation — Red Team vs Blue Team")
    print("=" * 60)
    print("  Building RAG knowledge base...")
    print("=" * 60 + "\n")

    # ── Step 1: RAG knowledge base ─────────────────────────────────────
    kb = RAGKnowledgeBase()
    kb.build()

    # ── Step 2: Core cryptographic infrastructure ──────────────────────
    root = RootAuthority()
    issuer = PerAgentCredentialIssuer(root)

    # ── Step 3: Agent populations ──────────────────────────────────────
    registry = AgentRegistry(
        n_honest=50,
        n_fraudulent=10,
        colluder_pct=0.3,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0
    )

    # ── Step 4: Verification and threshold management ──────────────────
    verifier = AdaptiveVerifier(root, issuer)
    threshold_manager = ThresholdManager(
        verifier=verifier,
        adaptation_window=30,
        step_size="medium",
        adaptation_enabled=True
    )

    # ── Step 5: Chain generator ────────────────────────────────────────
    queue = TransactionQueue(maxsize=500)
    generator = ChainGenerator(
        registry=registry,
        credential_issuer=issuer,
        queue=queue,
        rate_per_second=2
    )

    # ── Step 6: RL engine ──────────────────────────────────────────────
    rl_engine = RLEngine(
        registry=registry,
        detection_threshold=5,
        detection_window=20
    )

    # ── Step 7: SOC pipeline ───────────────────────────────────────────
    soc = SOCPipeline(
        knowledge_base=kb,
        state_manager=None,
        max_workers=3
    )

    # ── Step 8: State manager ──────────────────────────────────────────
    state = StateManager()
    state.update_generator_config(2)

    # ── Step 9: WebSocket server ───────────────────────────────────────
    server = WebSocketServer(
        state_manager=state,
        chain_generator=generator,
        verifier=verifier,
        threshold_manager=threshold_manager,
        rl_engine=rl_engine,
        registry=registry,
        colluder_manager=registry.colluder_manager
    )

    # ── Step 10: Start background threads ─────────────────────────────
    generator.start()
    server.start_processing_loop()

    print("\n" + "=" * 60)
    print("  System ready.")
    print("  Dashboard  : http://localhost:8000")
    print("  State API  : http://localhost:8000/state")
    print("  History    : http://localhost:8000/history")
    print("  Vuln rank  : http://localhost:8000/export/vulnerability-ranking")
    print("  ROC curve  : http://localhost:8000/export/roc-curve")
    print("  Benchmark  : http://localhost:8000/export/benchmark-dataset")
    print("=" * 60 + "\n")

    # ── Step 11: Start FastAPI server (blocking) ───────────────────────
    uvicorn.run(server.app, host="0.0.0.0", port=8000, log_level="warning")


if __name__ == "__main__":
    main()