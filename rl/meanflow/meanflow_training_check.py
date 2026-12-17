"""CPU checks for the public A14 path. No checkpoint or cluster is used."""

import unittest
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from meanflow_pdd_reference import NORMAL_CLOSE, annotate, compare, rate_at, rates
from meanflow_runtime import atomic_json, prompt_sequence


class TrainingTests(unittest.TestCase):
    def test_budget(self):
        def response(i, n, quality):
            row = dict(
                slot=i,
                episode_id="test",
                canonical_gold="target",
                group_idx=0,
                sampled_think=n,
                first_n=n,
                forced_n=2,
                ids=[1] * n + [NORMAL_CLOSE, 2, 3, 4, 5],
                completion_tokens=n + 3,
                stop_reason="eos",
                cut=n + 2,
                r_compile=1.0,
                canonical_match=1,
                canonical_pred=1,
                canonical_strict=1,
                global_reward=quality,
                object_spans=[(n + 2, n + 4, quality)],
            )
            annotate(row, 4096)
            return row

        group = [
            response(0, 1024, 0.8),
            response(1, 9216, 0.8),
            response(2, 9216, 0.9),
            response(3, 9216, 0.8),
            response(4, 9216, 0.8),
        ]
        compare(group)
        self.assertEqual(group[0]["thought_cost"], 0)
        self.assertEqual(group[1]["thought_linear"], 0.75)
        self.assertEqual(group[1]["thought_relative"], 0.5)
        self.assertEqual(group[2]["thought_relative"], 0)
        self.assertEqual(group[1]["body_content"], 2)
        self.assertEqual(group[1]["thought_content"], 9216)

    def test_full_update(self):
        from meanflow_pipeline_v66 import pipeline

        def rows():
            for slot in reversed(range(1280)):
                v = (slot % 5) / 4
                yield dict(
                    slot=slot,
                    group_idx=slot // 5,
                    r_compile=1.0,
                    r_box=v,
                    r_recall=v,
                    r_style=v,
                    r_label=v,
                    completion_tokens=33,
                    think_repeat_closed=slot % 5 == 0,
                    global_reward=v,
                    critic_reward=v,
                    budget_penalty=0.0,
                    stop_reason="eos",
                )

        blocks = list(pipeline(chain(rows(), [1.0]), 8))
        self.assertEqual(len(blocks), 160)
        slots = []
        for items, stats in blocks:
            self.assertEqual([r["slot"] % 8 for r, _ in items], list(range(8)))
            slots.extend(r["slot"] for r, _ in items)
        self.assertEqual(sorted(slots), list(range(1280)))
        self.assertLessEqual(stats["advantage_error"], 1e-6)
        self.assertEqual(stats["think_repeat_closed"], 256)

    def test_cursor_and_learning_rate(self):
        pool, old, swaps = prompt_sequence([{"episode_id": str(i)} for i in range(5344)])
        self.assertEqual((len(pool), len(swaps)), (251840, 101))
        self.assertEqual(pool[:960], old[:960])
        schedule = rates("v31_c6", 1e-6)
        self.assertEqual([rate_at(schedule, i) for i in (10, 20, 21, 1000)], [2e-6, 1e-6, 1e-6, 1e-6])

    def test_metadata_is_immutable(self):
        with TemporaryDirectory(prefix="meanflow_check_") as directory:
            p = Path(directory).resolve() / "meanflow_record.json"
            first = atomic_json(p, {"step": 21})
            self.assertEqual(atomic_json(p, {"step": 21}), first)
            with self.assertRaises(FileExistsError):
                atomic_json(p, {"step": 22})

    def test_no_redirect_or_proxy(self):
        from meanflow_transport import Loopback
        from requests import Response

        reply = Response()
        reply.status_code = 307
        reply._content_consumed = True
        with patch("meanflow_runtime.train", return_value={"ports": [30001, 30002]}):
            with Loopback() as session, patch("requests.Session.request", return_value=reply) as send:
                self.assertFalse(session.trust_env)
                with self.assertRaises(ValueError):
                    session.get("http://example.invalid")
                send.assert_not_called()
                with self.assertRaises(RuntimeError):
                    session.get("http://127.0.0.1:30001/model_info")
                self.assertFalse(send.call_args.kwargs["allow_redirects"])


if __name__ == "__main__":
    unittest.main()
