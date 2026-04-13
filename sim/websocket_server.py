import json
import asyncio
import threading
from datetime import datetime, timezone
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import os

from sim.state_manager import StateManager
from sim.agent_registry import AgentRegistry
from sim.chain_generator import ChainGenerator
from sim.adaptive_verifier import AdaptiveVerifier
from sim.threshold_manager import ThresholdManager
from sim.rl_engine import RLEngine
from sim.colluder_network import ColluderNetworkManager
from sim.research_outputs import ResearchOutputManager


class WebSocketServer:
    """
    FastAPI WebSocket server for the real-time dashboard.

    Responsibilities:
    - Serve dashboard.html at GET /
    - Push state to all connected clients every second via WebSocket
    - Accept control messages from dashboard (pause/resume/reset/export)
    - Accept parameter updates (rate, population, RL params, thresholds)
    - Serve /state and /history HTTP endpoints
    - Run the main processing loop in a background thread

    Architecture is identical to Project 4 — the WebSocket push
    pattern, action handling, and export endpoint are all consistent.

    Key additions over Project 4:
    - Population controls (honest/fraudulent count, colluder %)
    - RL parameter controls (alpha, gamma, epsilon decay)
    - Blue team controls (adaptation window, step size, toggle)
    - Research output export endpoints
    - Richer state snapshot covering all 8 charts
    """

    def __init__(
        self,
        state_manager: StateManager,
        chain_generator: ChainGenerator,
        verifier: AdaptiveVerifier,
        threshold_manager: ThresholdManager,
        rl_engine: RLEngine,
        registry: AgentRegistry,
        colluder_manager: ColluderNetworkManager
    ):
        self.state = state_manager
        self.generator = chain_generator
        self.verifier = verifier
        self.threshold_manager = threshold_manager
        self.rl_engine = rl_engine
        self.registry = registry
        self.colluder_manager = colluder_manager

        self.app = FastAPI()
        self._clients: list[WebSocket] = []
        self._clients_lock = asyncio.Lock()
        self._processing_thread = None
        self._push_task = None

        self._register_routes()

    # ── Route registration ──────────────────────────────────────────────

    def _register_routes(self) -> None:
        """Register all HTTP and WebSocket routes."""

        @self.app.get("/")
        async def serve_dashboard():
            dashboard_path = os.path.join(
                os.path.dirname(__file__), "dashboard.html"
            )
            with open(dashboard_path, "r") as f:
                content = f.read()
            return HTMLResponse(content)

        @self.app.get("/state")
        async def get_state():
            snapshot = self._build_snapshot()
            return JSONResponse(snapshot)

        @self.app.get("/history")
        async def get_history():
            return JSONResponse({
                "exported_at": datetime.now(timezone.utc).isoformat(),
                "transaction_feed": list(self.state._transaction_feed),
                "vulnerability_ranking": (
                    self.state.research.vulnerability_ranking.to_json()
                ),
                "roc_curve": self.state.research.roc_curve.to_json(),
                "benchmark_summary": (
                    self.state.research.benchmark_dataset.get_summary()
                ),
                "threshold_history": self.state._threshold_history
            })

        @self.app.get("/export/vulnerability-ranking")
        async def export_vulnerability_ranking():
            return JSONResponse(
                self.state.research.vulnerability_ranking.to_json()
            )

        @self.app.get("/export/roc-curve")
        async def export_roc_curve():
            return JSONResponse(
                self.state.research.roc_curve.to_json()
            )

        @self.app.get("/export/benchmark-dataset")
        async def export_benchmark_dataset():
            return JSONResponse(
                self.state.research.benchmark_dataset.to_json()
            )

        @self.app.websocket("/ws")
        async def websocket_endpoint(ws: WebSocket):
            await ws.accept()
            async with self._clients_lock:
                self._clients.append(ws)

            try:
                push_task = asyncio.create_task(
                    self._push_loop(ws)
                )
                async for message in ws.iter_text():
                    await self._handle_message(json.loads(message))
            except WebSocketDisconnect:
                pass
            finally:
                push_task.cancel()
                async with self._clients_lock:
                    if ws in self._clients:
                        self._clients.remove(ws)

    # ── WebSocket push ──────────────────────────────────────────────────

    async def _push_loop(self, ws: WebSocket) -> None:
        """Push state to a single client every second."""
        while True:
            try:
                snapshot = self._build_snapshot()
                await ws.send_json(snapshot)
            except Exception:
                break
            await asyncio.sleep(1.0)

    def _build_snapshot(self) -> dict:
        """Build complete dashboard state snapshot."""
        population_stats = self.registry.get_population_stats()
        strategy_history = self.rl_engine.get_strategy_history()
        colluder_profiles = self.colluder_manager.get_all_profiles()
        threshold_state = self.threshold_manager.get_current_state()

        return self.state.get_snapshot(
            population_stats=population_stats,
            strategy_history=strategy_history,
            colluder_profiles=colluder_profiles,
            threshold_state=threshold_state
        )

    # ── Message handling ────────────────────────────────────────────────

    async def _handle_message(self, message: dict) -> None:
        """
        Handle control messages from the dashboard.
        All actions run synchronously — state updates are
        immediate and reflected in the next push.
        """
        action = message.get("action", "")

        if action == "pause":
            self.generator.stop()
            self.state.set_paused(True)

        elif action == "resume":
            self.generator.start()
            self.state.set_paused(False)

        elif action == "reset":
            self.generator.stop()
            self.state.reset()
            self.threshold_manager.reset()
            self.rl_engine.reset()
            self.state.research.reset()
            self.generator.start()
            print("[websocket_server] Simulation reset")

        elif action == "update_rate":
            rate = message.get("rate", 2)
            self.generator.update_rate(rate)
            self.state.update_generator_config(rate)

        elif action == "update_population":
            n_honest = message.get("n_honest", 50)
            n_fraudulent = message.get("n_fraudulent", 10)
            colluder_pct = message.get("colluder_pct", 0.3)
            self.registry.update_population(
                n_honest, n_fraudulent, colluder_pct
            )

        elif action == "update_rl_params":
            self.rl_engine.update_rl_params(
                learning_rate=message.get("learning_rate"),
                discount_factor=message.get("discount_factor"),
                epsilon_decay=message.get("epsilon_decay")
            )

        elif action == "update_blue_team":
            window = message.get("adaptation_window")
            step_size = message.get("step_size")
            enabled = message.get("adaptation_enabled")

            if window is not None:
                self.threshold_manager.set_adaptation_window(window)
            if step_size is not None:
                self.threshold_manager.set_step_size(step_size)
            if enabled is not None:
                self.threshold_manager.set_adaptation_enabled(enabled)

        elif action == "export_all":
            pass  # Handled via HTTP endpoints

    # ── Processing loop ─────────────────────────────────────────────────

    def start_processing_loop(self) -> None:
        """Start the main processing loop in a background thread."""
        self._processing_thread = threading.Thread(
            target=self._processing_loop,
            daemon=True
        )
        self._processing_thread.start()
        print("[websocket_server] Processing loop started")

    def _processing_loop(self) -> None:
        """
        Main processing loop — runs in background thread.
        Pops chains from the queue, verifies them, routes
        results through RL engine and state manager.

        Also records strategy distribution snapshots and
        monitors threshold adaptations.
        """
        import queue as queue_module
        snapshot_interval = 50  # Record strategy snapshot every N transactions

        while True:
            try:
                chain = self.generator.queue.pop(timeout=0.1)
                if not chain:
                    continue

                # Verify the chain
                verdict = self.verifier.verify(chain)

                # Get current agent info for routing
                agent_id = chain.get("agent_id", "")
                agent_type = chain.get("agent_type", "honest")
                strategy = chain.get("strategy", "transact_honest")
                threshold_pressure = self.verifier.get_pressure_level()

                # Get agent trust score and survival
                agent = (
                    self.registry.honest_agents.get(agent_id) or
                    self.registry.fraudulent_agents.get(agent_id)
                )
                trust_score = agent.trust_score if agent else 0.0
                survival = agent.total_transactions if agent else 0

                # Route through RL engine
                rl_result = self.rl_engine.process_verdict(
                    verdict, threshold_pressure
                )
                flagged = rl_result.get("flagged", False)

                # Record in state manager
                self.state.record_verdict(
                    verdict=verdict,
                    agent_type=agent_type,
                    strategy=strategy,
                    agent_trust_score=trust_score,
                    agent_survival=survival,
                    flagged=flagged
                )

                # Record verdict in threshold manager
                self.threshold_manager.record_verdict(verdict)

                # Check if threshold adaptation occurred
                prev_count = self.threshold_manager.adaptation_count
                if self.threshold_manager.adaptation_count > prev_count:
                    threshold_snapshot = (
                        self.threshold_manager.current_thresholds.to_dict()
                    )
                    self.state.record_threshold_adaptation(
                        threshold_snapshot,
                        self.threshold_manager.get_threshold_history()
                    )
                    self.generator.update_threshold_pressure(
                        self.verifier.get_pressure_level()
                    )

                # Record strategy distribution snapshot
                if self.state.simulation_tick % snapshot_interval == 0:
                    self.rl_engine.record_generation()

            except Exception:
                pass