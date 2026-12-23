import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from persona_bench.book_utils import verify_quote
from persona_bench.counterfactual import arm_prompt, options
from persona_bench.trajectory import grade_checkpoint, scene_cut


class ModelStub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.prompts.append(payload["messages"][0]["content"])
        content = (
            json.dumps(self.server.responses.pop(0)) if self.server.responses else "A"
        )
        if payload["model"] == "reader":
            prompt = payload["messages"][0]["content"]
            target = "go" if "bold" in prompt else "wait"
            content = "A" if f"A) {target}" in prompt else "B"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(
            json.dumps(
                {
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                        }
                    ]
                }
            ).encode()
        )


class BenchTests(unittest.TestCase):
    def test_grounding(self):
        text = (
            "She closed the door.\n\nCHAPTER II\n"
            + "x" * 5000
            + "She boarded the train."
        )
        prefix = text[: scene_cut(text, text.index("She boarded"))]
        self.assertIsNotNone(verify_quote(prefix, "She closed the door"))
        self.assertIsNone(verify_quote(prefix, "She boarded the train"))
        state = {
            "traits_so_far": [
                {"evidence": "She closed the door"},
                {"evidence": "She boarded the train"},
            ]
        }
        audit = grade_checkpoint(text, len(prefix), state)
        self.assertEqual((audit["grounded"], audit["leaked"]), (1, 1))
        self.assertFalse(audit["leak_free"])

    def test_context(self):
        pair = dict(
            persona="careful",
            persona_alt="bold",
            situation="storm",
            gold="wait",
            action_alt="go",
        )
        block, real, alt = options(pair, 0)
        self.assertEqual(options(pair, 0, True)[1:], (alt, real))
        self.assertNotIn("storm", arm_prompt(pair, "blind", block))
        self.assertNotIn("careful", arm_prompt(pair, "control", block))
        self.assertIn("bold", arm_prompt(pair, "cf", block))

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.server = self.enterContext(
            ThreadingHTTPServer(("127.0.0.1", 0), ModelStub)
        )
        self.server.responses, self.server.prompts = [], []
        threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        ).start()
        self.addCleanup(self.server.shutdown)

    def run_cli(self, command, *args):
        env = dict(
            os.environ,
            API_BASE=f"http://127.0.0.1:{self.server.server_port}/v1",
            API_KEY="test",
            NO_PROXY="127.0.0.1",
        )
        subprocess.run(
            [str(Path(sys.executable).parent / command), *args],
            cwd=self.tmp,
            env=env,
            check=True,
            timeout=30,
        )
        self.assertEqual(self.server.responses, [])

    def test_book(self):
        action = "Mira boarded the last train"
        text = (
            "Mira kept her promise. " * 10
            + "\n\nCHAPTER II\n"
            + "The station was silent. " * 100
            + action
        )
        (self.tmp / "book.txt").write_text(text)
        self.server.responses = [
            dict(narration="third", protagonist="Mira", characters=[dict(name="Mira")]),
            dict(moments=[dict(quote=action, stakes=5)]),
            dict(traits_so_far=[dict(trait="loyal", evidence="Mira kept her promise")]),
            dict(action=action, action_quote=action, target_is_actor=True),
            dict(
                moment="At the station",
                observation="It is late",
                alternatives=["Wait outside", "Return home"],
            ),
            dict(same=[]),
            dict(rewritten=["Wait outside", "Return home", "Board the train"]),
        ]
        self.run_cli(
            "persona-book",
            "--book",
            "book.txt",
            "--model",
            "stub",
            "--no-strip",
            "--steps",
            "1",
        )
        path = next(self.tmp.glob("benchmark_results/trajectory_*_v3.json"))
        item = json.loads(path.read_text())["characters"]["Mira"]["trajectory"][0]
        self.assertTrue(item["eval_item"]["gold_quote_grounded"])
        self.assertEqual(item["checkpoint_grounding"]["grounded"], 1)
        self.assertNotIn(action, self.server.prompts[2])

    def test_posts(self):
        action = "I paid the outstanding balance"
        quotes = [
            "I always kept my promises",
            "I valued my family deeply",
            "I respected my older brother",
        ]
        text = ". ".join(quotes) + ". " + "The bills were due soon. " * 30 + action
        folder = self.tmp / "datasets/reddit_dilemmas"
        folder.mkdir(parents=True)
        (folder / "data.jsonl").write_text(
            json.dumps(
                dict(post_type="HISTORICAL", post_id="p", text=text, title="Bills")
            )
        )
        self.server.responses = [
            dict(action_quote=action, action=action, is_real_choice=True),
            dict(
                situation="An invoice arrived",
                alternatives=["Ignore it", "Ask for help"],
            ),
            dict(values=[dict(value="family", evidence=q) for q in quotes]),
            dict(reveals=False),
        ]
        self.run_cli("persona-posts", "--model", "stub", "--n", "1")
        item = json.loads(
            next(self.tmp.glob("benchmark_results/dilemmas_*.json")).read_text()
        )["items"][0]
        self.assertTrue(item["checks"]["usable"])
        for prompt in self.server.prompts[1:3]:
            self.assertNotIn(action, prompt)

        self.server.responses = [
            dict(
                action_alt="I asked for a payment plan",
                persona_alt="frugal",
                axis="risk",
            ),
            dict(same=False),
        ]
        self.run_cli("persona-bench", "--gen", "--gen-model", "stub", "--items", "1")
        pairs = json.loads(
            next(self.tmp.glob("benchmark_results/cfpairs_*.json")).read_text()
        )["pairs"]
        self.assertEqual(pairs[0]["gold"], action)
        self.assertEqual(pairs[0]["persona_alt"], "frugal")

        self.server.responses = [
            {
                "1": "I paid the outstanding balance on the bill using my savings.",
                "2": "I called the company and requested a payment plan for the bill.",
            },
            dict(same=True),
            dict(same=True),
            dict(same=False),
        ]
        self.run_cli(
            "persona-bench",
            "--normalize",
            "--norm-model",
            "stub",
            "--gen-model",
            "stub",
        )
        normalized = next(self.tmp.glob("benchmark_results/*_norm.json"))
        self.assertTrue(json.loads(normalized.read_text())["pairs"][0]["normalized"])

    def test_rlm_grounding(self):
        from persona_bench import trajectory_rlm as r

        book = (
            "Mira always helped her friends.\n\nChapter II\n"
            + "The town was silent. " * 110
            + "Mira crossed the river"
        )
        cfg = r.make_cfg("stub")
        with patch.object(
            r.fast_rlm,
            "run",
            side_effect=[
                {
                    "results": {
                        "moments": [
                            dict(quote="Mira crossed the river", stakes=5),
                            dict(quote="Mira stayed at home", stakes=4),
                        ]
                    }
                },
                {"results": {"traits_so_far": [], "backstory_so_far": "Helpful"}},
            ],
        ) as provider:
            forks, stats = r.rlm_find_forks(book, "Mira", [], 1, cfg)
            self.assertEqual(stats, dict(proposed=2, grounded=1))
            states, _ = r.rlm_fold(book, "Mira", [], [forks[0]["offset"]], cfg)
            self.assertEqual(states[0]["backstory_so_far"], "Helpful")
            self.assertNotIn(
                "crossed", provider.call_args.args[0]["context"]["new_text"]
            )

    def test_choice_scores(self):
        row = dict(
            id="p",
            item_id="i",
            source="novel",
            work="book",
            subject="reader",
            domain=None,
            situation="storm",
            persona="careful",
            persona_changed="bold",
            changed_axis="risk",
            change="more risk",
            change_direction="up",
            action_real="wait",
            action_alternative="go",
            action_real_full="wait",
            action_alternative_full="go",
        )
        Path(self.tmp, "pairs.jsonl").write_text(json.dumps(row))

        self.run_cli("persona-data", "--input", "pairs.jsonl")
        arms = "control,blind,persona,cf,options_only"
        self.run_cli(
            "persona-bench",
            "--models",
            "stub,reader",
            "--arms",
            arms,
            "--concurrency",
            "2",
        )
        result = next(Path(self.tmp, "benchmark_results").glob("counterfactual_*.json"))
        results = json.loads(result.read_text())["results"]
        self.assertEqual(results["reader"]["paired"], 1)
        scores = results["stub"]
        for arm in arms.split(",") + ["paired"]:
            self.assertEqual(scores[arm], 0.5)
        self.assertEqual(scores["lift"], 0)
        self.assertEqual(scores["realness_bias"], 0)
