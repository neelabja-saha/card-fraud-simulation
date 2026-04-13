import threading
from datetime import datetime, timezone
from collections import deque
from sim.adaptive_verifier import AdaptiveVerifier, ThresholdState
from sim.adaptive_verifier import (
    REASON_SPEND_BREACH, REASON_COUNT_EXCEEDED,
    REASON_TIME_VIOLATION, REASON_MCC_VIOLATION,
    REASON_SIGNATURE_INVALID, REASON_CHAIN_BROKEN,
    REASON_CHAIN_VALID
)


# Tightening and relaxing thresholds
ATTACK_DOMINANT_PCT = 0.08   # Tighten if attack > 8% of rejections
ATTACK_SUBSIDED_PCT = 0.03   # Relax if attack < 3% over longer window

# Step sizes for threshold adjustments
STEP_SIZES = {
    "small":  {"spend": 0.02, "count": 1, "time": 15, "depth": 0},
    "medium": {"spend": 0.05, "count": 2, "time": 30, "depth": 1},
    "large":  {"spend": 0.10, "count": 3, "time": 60, "depth": 1}
}

# Threshold bounds
SPEND_TOLERANCE_MIN = 0.60
SPEND_TOLERANCE_MAX = 1.00
COUNT_BUFFER_MIN = 0
COUNT_BUFFER_MAX = 0  # Disabled — count tightening removed
# Count buffer deliberately set to zero.
# Tightening transaction count limits punishes all agents including honest ones.
# Count circumvention (DCVE-008) is better addressed through root credential
# velocity monitoring — flagging root credentials that spawn new agents
# immediately after count limits are hit. This is a V2 enhancement.
# The Adaptive Verifier's hard count limit remains in force — agents
# that genuinely exceed their credential's count limit are still rejected.

TIME_GRACE_MIN = 0
TIME_GRACE_MAX = 120
MAX_CHAIN_DEPTH_MIN = 2
MAX_CHAIN_DEPTH_MAX = 4


class ThresholdManager:
    """
    Translates SOC pipeline attack pattern analysis into
    concrete threshold adjustments on the Adaptive Verifier.

    Sits between the SOC pipeline and the Adaptive Verifier:
    - SOC pipeline identifies dominant attack patterns
    - Threshold Manager maps patterns to threshold changes
    - Adaptive Verifier applies updated thresholds immediately

    Tightening rule: if attack pattern > 15% of rolling window
    Relaxing rule: if attack pattern < 5% over longer window

    All threshold changes are logged with timestamp and reason
    for Chart 3 (threshold evolution) in the dashboard.
    """

    def __init__(
        self,
        verifier: AdaptiveVerifier,
        adaptation_window: int = 100,
        step_size: str = "medium",
        adaptation_enabled: bool = True
    ):
        """
        Args:
            verifier            — adaptive verifier to update
            adaptation_window   — rolling window size for pattern detection
            step_size           — small/medium/large threshold step size
            adaptation_enabled  — blue team adaptation on/off toggle
        """
        self.verifier = verifier
        self.adaptation_window = adaptation_window
        self.step_size = step_size
        self.adaptation_enabled = adaptation_enabled
        self._lock = threading.Lock()

        # Current threshold state
        self.current_thresholds = ThresholdState()

        # Rolling window of recent verdicts
        self.verdict_window = deque(maxlen=adaptation_window)

        # Longer window for relaxing decisions
        self.relax_window = deque(maxlen=200)

        # Change log for Chart 3
        self.change_log = []

        # Tick counter — adaptation runs every N verdicts
        self.verdict_count = 0
        self.adaptation_count = 0

    # ── Verdict ingestion ───────────────────────────────────────────────

    def record_verdict(self, verdict: dict) -> None:
        """
        Record a verdict from the Adaptive Verifier.
        Triggers adaptation check every adaptation_window verdicts.

        Args:
            verdict — verdict dict from AdaptiveVerifier.verify()
        """
        with self._lock:
            reason = verdict.get("reason_code", "")
            self.verdict_window.append(reason)
            self.relax_window.append(reason)
            self.verdict_count += 1

            if (self.adaptation_enabled and
                    self.verdict_count % self.adaptation_window == 0):
                self._run_adaptation()

    # ── Adaptation logic ────────────────────────────────────────────────

    def _run_adaptation(self) -> None:
        """
        Analyse rolling window and apply threshold adjustments.
        Called automatically every adaptation_window verdicts.
        """
        if not self.verdict_window:
            return

        window_list = list(self.verdict_window)
        relax_list = list(self.relax_window)
        total = len(window_list)
        rejections = [r for r in window_list if r != REASON_CHAIN_VALID]
        total_rejections = max(len(rejections), 1)

        steps = STEP_SIZES[self.step_size]
        changed = False

        # ── Spend limit breach → tighten spend tolerance ───────────────
        spend_pct = window_list.count(REASON_SPEND_BREACH) / total
        spend_relax_pct = relax_list.count(REASON_SPEND_BREACH) / max(len(relax_list), 1)

        if spend_pct > ATTACK_DOMINANT_PCT:
            new_val = max(
                SPEND_TOLERANCE_MIN,
                self.current_thresholds.spend_tolerance - steps["spend"]
            )
            if new_val != self.current_thresholds.spend_tolerance:
                self.current_thresholds.spend_tolerance = new_val
                self._log_change(
                    "spend_tolerance", new_val,
                    "tighten", REASON_SPEND_BREACH, spend_pct
                )
                changed = True

        elif spend_relax_pct < ATTACK_SUBSIDED_PCT:
            new_val = min(
                SPEND_TOLERANCE_MAX,
                self.current_thresholds.spend_tolerance + steps["spend"]
            )
            if new_val != self.current_thresholds.spend_tolerance:
                self.current_thresholds.spend_tolerance = new_val
                self._log_change(
                    "spend_tolerance", new_val,
                    "relax", REASON_SPEND_BREACH, spend_relax_pct
                )
                changed = True

        # ── Count exceeded → tighten count buffer ─────────────────────
        count_pct = window_list.count(REASON_COUNT_EXCEEDED) / total
        count_relax_pct = relax_list.count(REASON_COUNT_EXCEEDED) / max(len(relax_list), 1)

        if count_pct > ATTACK_DOMINANT_PCT:
            new_val = min(
                COUNT_BUFFER_MAX,
                self.current_thresholds.count_buffer + steps["count"]
            )
            if new_val != self.current_thresholds.count_buffer:
                self.current_thresholds.count_buffer = new_val
                self._log_change(
                    "count_buffer", new_val,
                    "tighten", REASON_COUNT_EXCEEDED, count_pct
                )
                changed = True

        elif count_relax_pct < ATTACK_SUBSIDED_PCT:
            new_val = max(
                COUNT_BUFFER_MIN,
                self.current_thresholds.count_buffer - steps["count"]
            )
            if new_val != self.current_thresholds.count_buffer:
                self.current_thresholds.count_buffer = new_val
                self._log_change(
                    "count_buffer", new_val,
                    "relax", REASON_COUNT_EXCEEDED, count_relax_pct
                )
                changed = True

        # ── Time violation → tighten time grace ───────────────────────
        time_pct = window_list.count(REASON_TIME_VIOLATION) / total
        time_relax_pct = relax_list.count(REASON_TIME_VIOLATION) / max(len(relax_list), 1)

        if time_pct > ATTACK_DOMINANT_PCT:
            new_val = min(
                TIME_GRACE_MAX,
                self.current_thresholds.time_grace_seconds + steps["time"]
            )
            if new_val != self.current_thresholds.time_grace_seconds:
                self.current_thresholds.time_grace_seconds = new_val
                self._log_change(
                    "time_grace_seconds", new_val,
                    "tighten", REASON_TIME_VIOLATION, time_pct
                )
                changed = True

        elif time_relax_pct < ATTACK_SUBSIDED_PCT:
            new_val = max(
                TIME_GRACE_MIN,
                self.current_thresholds.time_grace_seconds - steps["time"]
            )
            if new_val != self.current_thresholds.time_grace_seconds:
                self.current_thresholds.time_grace_seconds = new_val
                self._log_change(
                    "time_grace_seconds", new_val,
                    "relax", REASON_TIME_VIOLATION, time_relax_pct
                )
                changed = True

        # ── MCC violation → tighten MCC scrutiny ──────────────────────
        mcc_pct = window_list.count(REASON_MCC_VIOLATION) / total
        mcc_relax_pct = relax_list.count(REASON_MCC_VIOLATION) / max(len(relax_list), 1)

        if mcc_pct > ATTACK_DOMINANT_PCT:
            if not self.current_thresholds.enhanced_mcc_scrutiny:
                self.current_thresholds.enhanced_mcc_scrutiny = True
                self._log_change(
                    "enhanced_mcc_scrutiny", True,
                    "tighten", REASON_MCC_VIOLATION, mcc_pct
                )
                changed = True

        elif mcc_relax_pct < ATTACK_SUBSIDED_PCT:
            if self.current_thresholds.enhanced_mcc_scrutiny:
                self.current_thresholds.enhanced_mcc_scrutiny = False
                self._log_change(
                    "enhanced_mcc_scrutiny", False,
                    "relax", REASON_MCC_VIOLATION, mcc_relax_pct
                )
                changed = True

        # ── Signature invalid → tighten chain depth ───────────────────
        sig_pct = window_list.count(REASON_SIGNATURE_INVALID) / total

        if sig_pct > ATTACK_DOMINANT_PCT and steps["depth"] > 0:
            new_val = max(
                MAX_CHAIN_DEPTH_MIN,
                self.current_thresholds.max_chain_depth - steps["depth"]
            )
            if new_val != self.current_thresholds.max_chain_depth:
                self.current_thresholds.max_chain_depth = new_val
                self._log_change(
                    "max_chain_depth", new_val,
                    "tighten", REASON_SIGNATURE_INVALID, sig_pct
                )
                changed = True

        elif sig_pct < ATTACK_SUBSIDED_PCT:
            new_val = min(
                MAX_CHAIN_DEPTH_MAX,
                self.current_thresholds.max_chain_depth + 1
            )
            if new_val != self.current_thresholds.max_chain_depth:
                self.current_thresholds.max_chain_depth = new_val
                self._log_change(
                    "max_chain_depth", new_val,
                    "relax", REASON_SIGNATURE_INVALID, sig_pct
                )
                changed = True

        # ── Push updated thresholds to verifier ───────────────────────
        if changed:
            self.current_thresholds.update_pressure()
            self.verifier.update_thresholds(self.current_thresholds)
            self.adaptation_count += 1
            print(f"[threshold_manager] Adaptation {self.adaptation_count} — "
                  f"pressure={self.current_thresholds.pressure_level}")

    # ── Manual controls ─────────────────────────────────────────────────

    def set_adaptation_enabled(self, enabled: bool) -> None:
        """Toggle blue team adaptation on/off from dashboard."""
        with self._lock:
            self.adaptation_enabled = enabled
        print(f"[threshold_manager] Adaptation {'enabled' if enabled else 'disabled'}")

    def set_adaptation_window(self, window: int) -> None:
        """Update adaptation window size from dashboard."""
        with self._lock:
            self.adaptation_window = max(50, min(500, window))
            self.verdict_window = deque(
                list(self.verdict_window)[-self.adaptation_window:],
                maxlen=self.adaptation_window
            )
        print(f"[threshold_manager] Window updated to {self.adaptation_window}")

    def set_step_size(self, step_size: str) -> None:
        """Update step size from dashboard (small/medium/large)."""
        if step_size in STEP_SIZES:
            with self._lock:
                self.step_size = step_size
            print(f"[threshold_manager] Step size set to {step_size}")

    def reset(self) -> None:
        """Reset all thresholds to baseline."""
        with self._lock:
            self.current_thresholds = ThresholdState()
            self.verdict_window.clear()
            self.relax_window.clear()
            self.verdict_count = 0
            self.adaptation_count = 0
            self.change_log.clear()
            self.verifier.update_thresholds(self.current_thresholds)
        print("[threshold_manager] Reset to baseline")

    # ── Logging and stats ───────────────────────────────────────────────

    def _log_change(
        self,
        threshold: str,
        new_value,
        direction: str,
        trigger_reason: str,
        trigger_pct: float
    ) -> None:
        """Log a threshold change for Chart 3."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "threshold": threshold,
            "new_value": new_value,
            "direction": direction,
            "trigger_reason": trigger_reason,
            "trigger_pct": round(trigger_pct * 100, 1),
            "verdict_count": self.verdict_count
        }
        self.change_log.append(entry)

    def get_threshold_history(self) -> list:
        """Return change log for Chart 3 (threshold evolution)."""
        return self.change_log.copy()

    def get_current_state(self) -> dict:
        """Return current threshold state for dashboard."""
        return {
            "thresholds": self.current_thresholds.to_dict(),
            "adaptation_enabled": self.adaptation_enabled,
            "adaptation_window": self.adaptation_window,
            "step_size": self.step_size,
            "verdict_count": self.verdict_count,
            "adaptation_count": self.adaptation_count,
            "recent_pattern": self._get_recent_pattern()
        }

    def _get_recent_pattern(self) -> dict:
        """
        Return percentage breakdown of recent reason codes.
        Used for dashboard display and SOC pipeline context.
        """
        if not self.verdict_window:
            return {}

        window_list = list(self.verdict_window)
        total = len(window_list)
        counts = {}
        for reason in window_list:
            counts[reason] = counts.get(reason, 0) + 1

        return {
            reason: round(count / total * 100, 1)
            for reason, count in sorted(
                counts.items(), key=lambda x: x[1], reverse=True
            )
        }


if __name__ == "__main__":
    from sim.key_manager import RootAuthority
    from sim.credential_issuer import PerAgentCredentialIssuer
    from sim.adaptive_verifier import AdaptiveVerifier, REASON_SPEND_BREACH

    print("[test] Initialising components...")
    root = RootAuthority()
    issuer = PerAgentCredentialIssuer(root)
    verifier = AdaptiveVerifier(root, issuer)
    manager = ThresholdManager(
        verifier=verifier,
        adaptation_window=10,
        step_size="medium"
    )

    print(f"\n[test] Initial state:")
    state = manager.get_current_state()
    print(f"  spend_tolerance : {state['thresholds']['spend_tolerance']}")
    print(f"  pressure_level  : {state['thresholds']['pressure_level']}")

    print(f"\n[test] Simulating 15 verdicts — 8 spend breaches...")
    for i in range(15):
        reason = REASON_SPEND_BREACH if i < 8 else "CHAIN_VALID"
        manager.record_verdict({"reason_code": reason})

    print(f"\n[test] State after adaptation:")
    state = manager.get_current_state()
    print(f"  spend_tolerance : {state['thresholds']['spend_tolerance']}")
    print(f"  pressure_level  : {state['thresholds']['pressure_level']}")
    print(f"  adaptations     : {state['adaptation_count']}")
    print(f"  recent pattern  : {state['recent_pattern']}")

    print(f"\n[test] Change log:")
    for entry in manager.get_threshold_history():
        print(f"  {entry['direction'].upper()} {entry['threshold']} "
              f"→ {entry['new_value']} "
              f"(trigger: {entry['trigger_reason']} "
              f"at {entry['trigger_pct']}%)")