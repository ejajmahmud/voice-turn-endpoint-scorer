import contextlib
import io
import json
import unittest
from voice_turn_endpoint_scorer import TurnSession, VoiceTurnEndpointScorer
from voice_turn_endpoint_scorer.cli import main


class TestVoiceTurnEndpointScorer(unittest.TestCase):
    def test_perfect_predictions_zero_false_interrupts(self):
        scorer = VoiceTurnEndpointScorer(early_tolerance_ms=50.0, max_delay_ms=1000.0)
        rep = scorer.score_sessions([
            TurnSession("s1", [1000.0, 3000.0], [1150.0, 3250.0], [(100.0, 1000.0), (2000.0, 3000.0)])
        ])
        self.assertEqual(rep.f1, 1.0)
        self.assertEqual(rep.false_interrupt_rate, 0.0)
        self.assertEqual(rep.missed_endpoint_rate, 0.0)
        self.assertAlmostEqual(rep.delay_mean_ms, 200.0)

    def test_mid_speech_barge_in_counted_as_early_cutoff_and_missed_eot(self):
        scorer = VoiceTurnEndpointScorer(early_tolerance_ms=50.0, max_delay_ms=800.0)
        rep = scorer.score_sessions([
            TurnSession(
                session_id="s2",
                true_eots_ms=[2000.0],
                predicted_eots_ms=[1200.0],  # inside [200, 2000] speech
                speech_segments=[(200.0, 2000.0)],
            )
        ])
        self.assertEqual(rep.tp, 0)
        self.assertEqual(rep.fp, 1)
        self.assertEqual(rep.fn, 1)
        self.assertEqual(rep.early_cutoff_count, 1)
        self.assertEqual(rep.false_interrupt_rate, 1.0)
        self.assertEqual(rep.missed_endpoint_rate, 1.0)

    def test_excessive_delay_counts_as_missed_endpoint(self):
        scorer = VoiceTurnEndpointScorer(max_delay_ms=500.0)
        rep = scorer.score_sessions([TurnSession("s3", [1000.0], [1900.0])])
        self.assertEqual(rep.tp, 0)
        self.assertEqual(rep.fn, 1)
        self.assertEqual(rep.fp, 1)

    def test_empty_sessions_and_invalid_params(self):
        rep = VoiceTurnEndpointScorer().score_sessions([])
        self.assertEqual(rep.session_count, 0)
        self.assertEqual(rep.f1, 0.0)
        with self.assertRaises(ValueError):
            VoiceTurnEndpointScorer(max_delay_ms=0.0)

    def test_cli_runs_demo(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["tp"], 2)
        self.assertEqual(out["fp"], 1)
        self.assertEqual(out["fn"], 1)
        self.assertEqual(out["early_cutoff_count"], 1)
