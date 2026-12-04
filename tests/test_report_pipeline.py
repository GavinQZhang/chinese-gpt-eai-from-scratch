"""Check the published model configurations, SFT targets, and cached inference."""
from pathlib import Path
import sys
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/general_to_embodied"),
                str(ROOT / "experiments/scale_attribution")]
from model.gpt import Config, GPT
from shared import ARCHS, PARAMS, encode_sft, sft_batch, tokenizer
from runtime import generate_batch, parse, encode


class ReportPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_exact_report_counts(self):
        for size in ("S", "L"):
            m = GPT(Config(**ARCHS[size]))
            self.assertEqual(sum(p.numel() for p in m.parameters()), PARAMS[size])
            self.assertIs(m.head.weight, m.token.weight)

    def test_answer_eos_and_padding_targets(self):
        tok = tokenizer()
        row = {"question": "什么是梯度？", "status": "A", "answer": "梯度由各参数的偏导数组成。"}
        x, y = encode_sft(tok, row)
        prefix = encode(tok, row["question"])
        target = tok.encode("回答：" + row["answer"]).ids + [2]
        self.assertEqual(y[:len(prefix)-1], [-100] * (len(prefix)-1))
        self.assertEqual(y[len(prefix)-1:], target)
        self.assertEqual(x[:len(prefix)], prefix)
        self.assertEqual(y[-1], 2)
        xx, yy = sft_batch([(x, y), ([1, 4], [-100, 2])], device="cpu")
        self.assertTrue(torch.all(yy[1, 2:] == -100))
        self.assertTrue(torch.all(xx[1, 2:] == 0))
        self.assertEqual(int((yy != -100).sum()), len(target) + 1)

    def test_cached_batch_equals_full_forward(self):
        class IdTokenizer:
            def decode(self, seq):
                return ",".join(map(str, seq))
        torch.manual_seed(711)
        model = GPT(Config(vocab=32, context=32, width=32, heads=4, layers=2, ffn=64)).eval()
        prefixes = [[1, 6], [1, 7, 9, 11]]
        cached = generate_batch(model, IdTokenizer(), prefixes, maximum=8)
        for prefix, actual in zip(prefixes, cached):
            ids = prefix[:]
            output = []
            eos = False
            for _ in range(8):
                with torch.no_grad():
                    scores = model(torch.tensor([ids]))[0, -1].float()
                scores[[0, 1, 3]] = -torch.inf
                nxt = int(scores.argmax())
                if nxt == 2:
                    eos = True
                    break
                output.append(nxt)
                ids.append(nxt)
            self.assertEqual(actual, {"raw": IdTokenizer().decode(output), "eos": eos, "tokens":len(output)})

    def test_input_and_status_boundaries(self):
        tok = tokenizer()
        for bad in (None, "", " ", "x" * 4001):
            with self.assertRaises(ValueError):
                encode(tok, bad)
        with self.assertRaises(ValueError):
            encode(tok, "机器人", context=8, maximum=112)
        self.assertEqual(parse("回答：梯度由偏导数组成。", True)[0], "A")
        self.assertEqual(parse("需补充：请提供传感器配置。", True)[0], "C")
        self.assertEqual(parse("范围外：该问题不属于此任务。", True)[0], "O")
        self.assertEqual(parse("回答：未结束", False)[0], "invalid")


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
