import io
import unittest
import torch
from torch.nn import functional as F
from model.gpt import Config, GPT, generate, sample


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.m = GPT(Config(vocab=32, context=12, width=32, heads=4, layers=2, ffn=64))
        self.x = torch.tensor([[4, 5, 6, 7]])

    def test_count(self):
        m = GPT(Config())
        self.assertEqual(sum(p.numel() for p in m.parameters()), 17440512)
        self.assertIs(m.head.weight, m.token.weight)

    def test_causal_padding(self):
        logits = self.m(self.x)
        self.assertEqual(logits.shape, (1, 4, 32))
        changed = self.x.clone()
        changed[:, -1] = 15
        torch.testing.assert_close(logits[:, :-1], self.m(changed)[:, :-1])
        x = torch.tensor([[0, 0, 4, 5, 6, 7], [4, 5, 6, 7, 0, 0]])
        padded = self.m(x, x != 0)
        torch.testing.assert_close(padded[0, 2:], logits[0])
        torch.testing.assert_close(padded[1, :4], logits[0])

    def test_overfit_gradient_and_save(self):
        opt = torch.optim.AdamW(self.m.parameters(), lr=.015)
        for _ in range(45):
            opt.zero_grad()
            loss = F.cross_entropy(self.m(self.x[:, :-1])[0], self.x[0, 1:])
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNotNone(self.m.blocks[0].attention.qkv.weight.grad)
            opt.step()
        self.assertLess(loss.item(), .05)
        buffer = io.BytesIO()
        torch.save(self.m.state_dict(), buffer)
        buffer.seek(0)
        restored = GPT(self.m.cfg)
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        torch.testing.assert_close(restored(self.x), self.m(self.x))
        self.assertEqual(generate(restored, [4], 3), [5, 6, 7])
        self.assertEqual(generate(restored, [4], 3, eos=5), [])
        self.assertEqual(sample(torch.tensor([[1., 9., 0.]]), .8, 1, .9).item(), 1)
