"""Small digit-level GRU language model (needs the `neural` extra: torch).

Each book is a sequence that starts with a start symbol (index 10). Training
uses mini-batches of fixed-length windows and stops early on two training
books held out from the fit, so the test fold is never seen before it is
scored. Torch runs on one CPU thread with deterministic algorithms, so a run
gives the same numbers every time on the same machine.
"""

import math

START = 10
PAD = -100
SEQ = 64
BATCH = 16
MAX_EPOCHS = 150
PATIENCE = 10


def _torch():
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return torch


class GRU:
    def __init__(self, hidden, seed):
        self.hidden, self.seed = hidden, seed
        self.torch = torch = _torch()
        nn = torch.nn
        torch.manual_seed(seed)
        self.net = nn.ModuleDict({
            "emb": nn.Embedding(11, 16),
            "rnn": nn.GRU(16, hidden, batch_first=True),
            "out": nn.Linear(hidden, 10),
        })
        self.epochs = 0

    def _forward(self, x, h=None):
        y, h = self.net["rnn"](self.net["emb"](x), h)
        return self.net["out"](y), h

    def _windows(self, books):
        """Training windows as padded (inputs, targets) tensors."""
        torch = self.torch
        xs, ys = [], []
        for t in books:
            seq = [START] + [int(d) for d in t]
            for i in range(0, len(t), SEQ):
                y = seq[i + 1:i + SEQ + 1]
                x = seq[i:i + len(y)]
                xs.append(x + [START] * (SEQ - len(x)))
                ys.append(y + [PAD] * (SEQ - len(y)))
        return torch.tensor(xs), torch.tensor(ys)

    def _bits(self, books):
        torch = self.torch
        total, n = 0.0, 0
        with torch.no_grad():
            for t in books:
                if not t:
                    continue
                x = torch.tensor([[START] + [int(d) for d in t[:-1]]])
                y = torch.tensor([int(d) for d in t])
                logits, _ = self._forward(x)
                total += torch.nn.functional.cross_entropy(logits[0], y, reduction="sum").item()
                n += len(t)
        return total / math.log(2), n

    def fit(self, books):
        torch = self.torch
        books = [b for b in books if b]
        val, train = books[:2], books[2:]
        xs, ys = self._windows(train)
        opt = torch.optim.Adam(self.net.parameters(), lr=5e-3)
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state, stale = float("inf"), None, 0
        for epoch in range(MAX_EPOCHS):
            self.net.train()
            order = torch.randperm(len(xs), generator=gen)
            for i in range(0, len(xs), BATCH):
                idx = order[i:i + BATCH]
                logits, _ = self._forward(xs[idx])
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, 10), ys[idx].reshape(-1), ignore_index=PAD)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            self.net.eval()
            bits, n = self._bits(val)
            if bits / n < best - 1e-4:
                best, stale = bits / n, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                self.epochs = epoch + 1
            else:
                stale += 1
                if stale >= PATIENCE:
                    break
        self.net.load_state_dict(best_state)
        return self

    def bits(self, books):
        """Total bits and digit count needed to encode `books`."""
        self.net.eval()
        return self._bits(books)

    def sample(self, rng, length):
        torch = self.torch
        self.net.eval()
        x, h, out = torch.tensor([[START]]), None, ""
        with torch.no_grad():
            for _ in range(length):
                logits, h = self._forward(x, h)
                p = torch.softmax(logits[0, -1], dim=0).tolist()
                d = rng.choices(range(10), weights=p)[0]
                out += str(d)
                x = torch.tensor([[d]])
        return out
