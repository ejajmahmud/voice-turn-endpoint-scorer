"""Core evaluator for voice-AI end-of-turn (EOT) detection models."""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union


@dataclass
class TurnSession:
    session_id: str
    true_eots_ms: List[float]
    predicted_eots_ms: List[float]
    speech_segments: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class SessionScore:
    session_id: str
    tp: int
    fp: int
    fn: int
    early_cutoffs: int
    precision: float
    recall: float
    f1: float
    false_interrupt_rate: float
    missed_endpoint_rate: float
    delays_ms: List[float]


@dataclass
class VoiceEndpointReport:
    session_count: int
    total_true_endpoints: int
    total_predictions: int
    tp: int
    fp: int
    fn: int
    early_cutoff_count: int
    precision: float
    recall: float
    f1: float
    false_interrupt_rate: float
    missed_endpoint_rate: float
    delay_mean_ms: float
    delay_p50_ms: float
    delay_p95_ms: float
    per_session: Dict[str, SessionScore] = field(default_factory=dict)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    frac = rank - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 4)


def _coerce_session(item: Union[TurnSession, Dict[str, Any]], idx: int) -> TurnSession:
    if isinstance(item, TurnSession):
        return item
    segs = [(float(s[0]), float(s[1])) for s in (item.get("speech_segments") or [])]
    return TurnSession(
        session_id=str(item.get("session_id") or f"sess-{idx}"),
        true_eots_ms=[float(x) for x in item.get("true_eots_ms") or []],
        predicted_eots_ms=[float(x) for x in item.get("predicted_eots_ms") or []],
        speech_segments=segs,
    )


class VoiceTurnEndpointScorer:
    """Scores EOT triggers against ground-truth turn endpoints and active speech segments."""

    def __init__(self, early_tolerance_ms: float = 50.0, max_delay_ms: float = 1500.0) -> None:
        if early_tolerance_ms < 0 or max_delay_ms <= 0:
            raise ValueError("Invalid tolerance or max_delay_ms")
        self.early_tolerance_ms = early_tolerance_ms
        self.max_delay_ms = max_delay_ms

    @staticmethod
    def _is_inside_speech(ts_ms: float, segments: Sequence[Tuple[float, float]], tol_ms: float) -> bool:
        for s, e in segments:
            if s < ts_ms < e - tol_ms:
                return True
        return False

    def score_session(self, session: Union[TurnSession, Dict[str, Any]]) -> SessionScore:
        sess = _coerce_session(session, 0)
        trues = sorted(sess.true_eots_ms)
        preds = sorted(sess.predicted_eots_ms)

        matched_true: Set[int] = set()
        tp = 0
        fp = 0
        early_cutoffs = 0
        delays: List[float] = []

        for p_ts in preds:
            if self._is_inside_speech(p_ts, sess.speech_segments, self.early_tolerance_ms):
                fp += 1
                early_cutoffs += 1
                continue

            best_idx: Optional[int] = None
            best_dist = float("inf")
            for t_idx, t_ts in enumerate(trues):
                if t_idx in matched_true:
                    continue
                if t_ts - self.early_tolerance_ms <= p_ts <= t_ts + self.max_delay_ms:
                    dist = abs(p_ts - t_ts)
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = t_idx

            if best_idx is not None:
                matched_true.add(best_idx)
                tp += 1
                delays.append(max(0.0, p_ts - trues[best_idx]))
            else:
                fp += 1

        fn = len(trues) - len(matched_true)
        precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if not trues else 0.0)
        recall = tp / len(trues) if trues else (1.0 if not preds else 0.0)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        fir = fp / len(preds) if preds else 0.0
        mer = fn / len(trues) if trues else 0.0

        return SessionScore(
            session_id=sess.session_id,
            tp=tp,
            fp=fp,
            fn=fn,
            early_cutoffs=early_cutoffs,
            precision=round(precision, 6),
            recall=round(recall, 6),
            f1=round(f1, 6),
            false_interrupt_rate=round(fir, 6),
            missed_endpoint_rate=round(mer, 6),
            delays_ms=[round(d, 4) for d in delays],
        )

    def score_sessions(self, sessions: Sequence[Union[TurnSession, Dict[str, Any]]]) -> VoiceEndpointReport:
        if not sessions:
            return VoiceEndpointReport(0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {})

        per_session: Dict[str, SessionScore] = {}
        all_delays: List[float] = []
        tot_tp = tot_fp = tot_fn = tot_early = tot_true = tot_pred = 0

        for idx, raw in enumerate(sessions):
            sess = _coerce_session(raw, idx)
            sc = self.score_session(sess)
            per_session[sess.session_id] = sc
            tot_tp += sc.tp
            tot_fp += sc.fp
            tot_fn += sc.fn
            tot_early += sc.early_cutoffs
            tot_true += len(sess.true_eots_ms)
            tot_pred += len(sess.predicted_eots_ms)
            all_delays.extend(sc.delays_ms)

        precision = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else (1.0 if tot_true == 0 else 0.0)
        recall = tot_tp / tot_true if tot_true > 0 else (1.0 if tot_pred == 0 else 0.0)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        fir = tot_fp / tot_pred if tot_pred > 0 else 0.0
        mer = tot_fn / tot_true if tot_true > 0 else 0.0
        mean_delay = round(sum(all_delays) / len(all_delays), 4) if all_delays else 0.0

        return VoiceEndpointReport(
            session_count=len(sessions),
            total_true_endpoints=tot_true,
            total_predictions=tot_pred,
            tp=tot_tp,
            fp=tot_fp,
            fn=tot_fn,
            early_cutoff_count=tot_early,
            precision=round(precision, 6),
            recall=round(recall, 6),
            f1=round(f1, 6),
            false_interrupt_rate=round(fir, 6),
            missed_endpoint_rate=round(mer, 6),
            delay_mean_ms=mean_delay,
            delay_p50_ms=_percentile(all_delays, 50.0),
            delay_p95_ms=_percentile(all_delays, 95.0),
            per_session=per_session,
        )
