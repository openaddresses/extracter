"""Character-level sequence taggers.

Both share: char + case embeddings -> residual convolutions (local context,
relative position) -> a sequence encoder -> per-character tag logits.
  arch="lstm":        BiLSTM encoder
  arch="transformer": pre-norm Transformer encoder with sinusoidal positions
  arch="cnn":         dilated residual convolutions only (fast on CPU)
"""

import math

import torch
from torch import nn

from .labels import NUM_TAGS


def sinusoid(n, d, device):
    pos = torch.arange(n, device=device, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, device=device, dtype=torch.float32)
    ang = pos / torch.pow(10000.0, i / d)
    pe = torch.zeros(n, d, device=device)
    pe[:, 0::2] = torch.sin(ang)
    pe[:, 1::2] = torch.cos(ang)
    return pe


class Tagger(nn.Module):
    def __init__(self, vocab_size, emb=96, case_emb=8, conv=192, hidden=192, layers=2, dropout=0.1,
                 arch="lstm", heads=4, ff=768):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, emb=emb, case_emb=case_emb, conv=conv, hidden=hidden,
                           layers=layers, dropout=dropout, arch=arch, heads=heads, ff=ff)
        self.arch = arch
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.case = nn.Embedding(3, case_emb)
        self.proj = nn.Conv1d(emb + case_emb, conv, 1)
        self.convs = nn.ModuleList([nn.Conv1d(conv, conv, k, padding=k // 2) for k in (3, 5, 3)])
        self.norms = nn.ModuleList([nn.LayerNorm(conv) for _ in self.convs])
        self.drop = nn.Dropout(dropout)
        if arch == "lstm":
            self.lstm = nn.LSTM(conv, hidden, num_layers=layers, bidirectional=True, batch_first=True,
                                dropout=dropout if layers > 1 else 0)
            out_dim = 2 * hidden
        elif arch == "cnn":
            # dilated residual convs: receptive field grows to ~2*sum(dilations) chars
            dil = [(1, 2, 4, 8, 16)[i % 5] for i in range(layers)]
            self.dconvs = nn.ModuleList([nn.Conv1d(conv, conv, 3, dilation=d, padding=d) for d in dil])
            self.dnorms = nn.ModuleList([nn.LayerNorm(conv) for _ in dil])
            out_dim = conv
        else:
            layer = nn.TransformerEncoderLayer(conv, heads, ff, dropout, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.final_norm = nn.LayerNorm(conv)
            out_dim = conv
        self.out = nn.Linear(out_dim, NUM_TAGS)

    def forward(self, ids, cases, lengths=None):
        x = torch.cat([self.emb(ids), self.case(cases)], dim=-1)
        x = self.proj(x.transpose(1, 2))
        for conv, norm in zip(self.convs, self.norms):
            y = torch.relu(conv(x))
            x = norm((x + y).transpose(1, 2)).transpose(1, 2)
        x = self.drop(x.transpose(1, 2))
        if self.arch == "cnn":
            x = x.transpose(1, 2)
            for conv, norm in zip(self.dconvs, self.dnorms):
                y = torch.relu(conv(x))
                x = norm((x + y).transpose(1, 2)).transpose(1, 2)
            x = x.transpose(1, 2)
        elif self.arch == "lstm":
            if lengths is not None:
                x = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
                x, _ = self.lstm(x)
                x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True, total_length=ids.shape[1])
            else:
                x, _ = self.lstm(x)
        else:
            x = x + sinusoid(x.shape[1], x.shape[2], x.device) * (1.0 / math.sqrt(x.shape[2]))
            pad = ids == 0
            x = self.final_norm(self.encoder(x, src_key_padding_mask=pad if pad.any() else None))
        return self.out(self.drop(x))


class TokenTagger(nn.Module):
    """Token-level tagger over hashed features: sum of feature embeddings ->
    dilated residual convs (optionally a small BiLSTM) -> per-token tags.

    Padded token positions are zeroed before every convolution so batched and
    unbatched inference give identical results."""

    def __init__(self, table_size, dim=64, conv=96, layers=4, lstm=0, dropout=0.1, score=False):
        super().__init__()
        self.config = dict(table_size=table_size, dim=dim, conv=conv, layers=layers, lstm=lstm, dropout=dropout,
                           score=score)
        self.table_size = table_size
        self.emb = nn.Embedding(table_size + 1, dim, padding_idx=table_size)
        self.norm0 = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, conv)
        dil = [(1, 2, 4, 8)[i % 4] for i in range(layers)]
        self.convs = nn.ModuleList([nn.Conv1d(conv, conv, 3, dilation=d, padding=d) for d in dil])
        self.norms = nn.ModuleList([nn.LayerNorm(conv) for _ in dil])
        self.lstm = nn.LSTM(conv, lstm, batch_first=True, bidirectional=True) if lstm else None
        self.drop = nn.Dropout(dropout)
        width = 2 * lstm if lstm else conv
        self.out = nn.Linear(width, NUM_TAGS)
        # string-level "contains an address" logit from mean- and max-pooled token states
        self.score_head = nn.Linear(2 * width, 1) if score else None

    def forward(self, feats, mask, with_score=False):
        m = mask.unsqueeze(-1).to(torch.float32)
        x = self.emb(feats).sum(2)
        x = self.proj(torch.relu(self.norm0(x))) * m
        for conv, norm in zip(self.convs, self.norms):
            y = torch.relu(conv(x.transpose(1, 2))).transpose(1, 2)
            x = norm(x + self.drop(y)) * m
        if self.lstm is not None:
            x, _ = self.lstm(x)
        logits = self.out(self.drop(x))
        if not with_score:
            return logits
        mf = mask.unsqueeze(-1).to(x.dtype)
        mean = (x * mf).sum(1) / mf.sum(1).clamp(min=1)
        mx = x.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
        return logits, self.score_head(torch.cat([mean, mx], -1)).squeeze(-1)


class Finder(nn.Module):
    """Stage-1 finder: a small dilated conv stack over a (frozen) TokenTagger's embedded
    tokens that labels each token none / address / phone, so long texts only need the
    full tagger where something was found."""

    def __init__(self, dim=64, conv=32, dilations=(1, 2, 4), dropout=0.1):
        super().__init__()
        self.config = dict(dim=dim, conv=conv, dilations=list(dilations), dropout=dropout)
        self.proj = nn.Linear(dim, conv)
        self.convs = nn.ModuleList([nn.Conv1d(conv, conv, 3, dilation=d, padding=d) for d in dilations])
        self.norms = nn.ModuleList([nn.LayerNorm(conv) for _ in dilations])
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(conv, 3)

    def forward(self, e, mask):
        """e: [B, T, dim] embedded tokens (after the tagger's norm0 + ReLU)."""
        m = mask.unsqueeze(-1).to(e.dtype)
        x = self.proj(e) * m
        for conv, norm in zip(self.convs, self.norms):
            y = torch.relu(conv(x.transpose(1, 2))).transpose(1, 2)
            x = norm(x + self.drop(y)) * m
        return self.out(x)
