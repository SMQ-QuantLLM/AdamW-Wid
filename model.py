"""Byte-level causal language model for the streaming prototype."""

import torch
from torch import nn


class ByteLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["width"]
        self.context = cfg["context"]
        self.token = nn.Embedding(256, d)
        self.pos = nn.Embedding(self.context, d)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d,
                cfg["heads"],
                d * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(cfg["layers"])
        )
        self.norm = nn.LayerNorm(d)
        self.output = nn.Linear(d, 256, bias=False)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(self.context, self.context, dtype=torch.bool), 1),
            persistent=False,
        )

    def forward(self, x):
        length = x.shape[1]
        h = self.token(x) + self.pos(torch.arange(length, device=x.device))
        for layer in self.blocks:
            h = layer(h, src_mask=self.mask[:length, :length], is_causal=True)
        return self.output(self.norm(h))

    @torch.inference_mode()
    def generate(self, prompt, count, temperature=0.0, seed=0):
        self.eval()
        data = bytearray(prompt.encode("utf-8"))
        if not data:
            raise ValueError("Enter a nonempty prompt")
        gen = torch.Generator().manual_seed(seed)
        for _ in range(count):
            ids = torch.tensor([list(data[-self.context :])], device=self.token.weight.device)
            logits = self(ids)[0, -1].cpu()
            if temperature:
                token = torch.multinomial((logits / temperature).softmax(-1), 1, generator=gen)
            else:
                token = logits.argmax()
            data.append(int(token.item()))
        return data.decode("utf-8", errors="replace")
