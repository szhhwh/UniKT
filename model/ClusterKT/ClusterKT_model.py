"""Cluster-driven learning and forgetting (Luo et al., Algorithm 1)."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from model.layers.attention import multihead_attention


class OnlineClusters(nn.Module):
    """Exercise, performance and learning centers indexed by a common assignment."""

    def __init__(self, count, dim):
        super().__init__()
        # Hard routing only uses random prototypes until a cluster has members.
        self.register_buffer(
            "exercise", nn.init.xavier_uniform_(torch.empty(count, dim))
        )
        self.performance = nn.Parameter(torch.empty(count, dim))
        self.learning = nn.Parameter(torch.empty(count, dim))
        nn.init.xavier_uniform_(self.performance)
        nn.init.xavier_uniform_(self.learning)
        self.add = nn.Linear(dim, dim)
        self.erase = nn.Linear(dim, dim)
        self.knowledge = nn.Linear(dim, dim)
        self.gain = nn.Linear(2 * dim, dim)
        self.reset = nn.Linear(2 * dim, dim)

    @torch.no_grad()
    def assign(self, exercise, mask):
        # Only the discrete nearest-center search is non-differentiable.
        batch, length, _ = exercise.shape
        centers = F.normalize(self.exercise, dim=-1).repeat(batch, 1, 1)
        sums = torch.zeros_like(centers)
        rows = torch.arange(batch, device=exercise.device)
        normalized = F.normalize(exercise, dim=-1)
        assignments = []
        for t in range(length):
            valid = mask[:, t, None]
            n = (centers * normalized[:, t, None]).sum(-1).argmax(-1)
            assignments.append(n)
            total = sums[rows, n] + exercise[:, t] * valid
            sums[rows, n] = total
            centers[rows, n] = torch.where(
                valid, F.normalize(total, dim=-1), centers[rows, n]
            )
        return torch.stack(assignments, 1)

    @staticmethod
    def prefix(links, increment, retain=None):
        """Compose consecutive updates x -> a*x+b within each cluster in log T steps."""
        rows = torch.arange(increment.size(0), device=increment.device)[:, None]
        b = F.pad(increment, (0, 0, 1, 0))
        if retain is not None:
            a = F.pad(retain, (0, 0, 1, 0), value=1.0)
        for parent in links:
            if retain is None:
                b = b + b[rows, parent]
            else:
                b = b + a * b[rows, parent]
                a = a * a[rows, parent]
        if retain is None:
            return b[:, 1:]
        return a[:, 1:], b[:, 1:]

    def forward(self, exercise, response, mask):
        indices = self.assign(exercise, mask)
        latest = _latest(indices, mask, self.exercise.size(0))
        previous = (
            F.pad(latest[:, :-1], (0, 0, 1, 0))
            .gather(2, indices.unsqueeze(-1))
            .squeeze(-1)
        )
        parent = F.pad(previous, (1, 0))
        links = []
        for _ in range((indices.size(1) - 1).bit_length()):
            links.append(parent)
            parent = parent.gather(1, parent)

        # Eq. 5: sum(1 - cos(e, center)) = count - center . sum(unit(e)).
        members = torch.cat(
            (
                exercise,
                F.normalize(exercise, dim=-1),
                torch.ones_like(exercise[:, :, :1]),
            ),
            -1,
        )
        total, direction, count = self.prefix(links, members).split(
            (exercise.size(-1), exercise.size(-1), 1), dim=-1
        )
        costs = count.squeeze(-1) - (F.normalize(total, dim=-1) * direction).sum(-1)
        losses = F.pad(costs, (1, 0)).gather(1, latest.flatten(1)).view_as(latest)
        loss = (losses.sum(-1) * mask).sum()

        a, b = self.prefix(
            links,
            self.add(response).tanh() * response,
            1 - self.erase(response).sigmoid(),
        )
        performance = a * self.performance[indices] + b
        x = torch.cat((exercise, performance), dim=-1)
        gain = self.gain(x).sigmoid() * self.knowledge(exercise).tanh()
        reset = self.reset(x).sigmoid()
        a, b = self.prefix(links, (1 - reset) * gain, reset)
        learning = a * self.learning[indices] + b
        return indices, latest, performance, learning, loss


def _latest(indices, valid, count):
    """Last completed update of each cluster at each step. Zero denotes unused."""
    steps = torch.arange(1, indices.size(1) + 1, device=indices.device)
    updates = indices.new_zeros(*indices.shape, count)
    updates.scatter_(2, indices.unsqueeze(-1), (steps * valid).unsqueeze(-1))
    return updates.cummax(dim=1).values


def _centers(history, latest):
    rows = torch.arange(history.size(0), device=history.device)[:, None, None]
    return history[rows, (latest - 1).clamp_min(0)]


class ForgettingAttention(nn.Module):
    """Equations 16-21 with temporal keys and contemporaneous cluster values."""

    def __init__(self, dim, heads, clusters, dropout):
        super().__init__()
        self.heads = heads
        self.clusters = clusters
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim)
        self.difficulty = nn.Linear(2 * dim, heads)
        self.dropout = nn.Dropout(dropout)

    def forward(self, exercise, performance, learning, indices, latest, visible):
        b, t, d = exercise.shape
        q = self.query(exercise).view(b, t, self.heads, -1).transpose(1, 2)
        k = self.key(exercise).view(b, t, self.heads, -1).transpose(1, 2)
        scores = q @ k.transpose(-1, -2)
        visible = visible[:, None]

        def weights(x):
            return (
                x.masked_fill(~visible, torch.finfo(x.dtype).min)
                .softmax(-1)
                .masked_fill(~visible, 0.0)
            )

        # Eq. 19 normalizes the unscaled dot products before summing the tail.
        prob = weights(scores)
        dq = prob.sum(-1, keepdim=True) - prob.cumsum(-1)
        mu = self.difficulty(torch.cat((exercise, performance), -1)).sigmoid()
        unit = F.normalize(learning, dim=-1)
        similarities = (unit.unsqueeze(2) * _centers(unit, latest)).sum(-1)
        slots = indices[:, None, :].expand(-1, t, -1)
        dv = similarities.gather(2, slots)
        decay = (-mu.transpose(1, 2).unsqueeze(-1) * dq * dv[:, None]).exp()
        attention = self.dropout(weights(scores * decay / math.sqrt(d // self.heads)))

        # Keys that visited the same cluster share its current value (Fig. 2).
        mass = attention.new_zeros(b, self.heads, t, self.clusters)
        mass.scatter_add_(-1, slots[:, None].expand_as(attention), attention)
        centers = _centers(self.value(learning), latest).view(
            b, t, self.clusters, self.heads, -1
        )
        output = torch.einsum("bhtn,btnhd->bthd", mass, centers)
        return self.output(output.reshape(b, t, d))


class PredictionBlock(nn.Module):
    def __init__(self, dim, heads, hidden, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, forgetting, performance, blocked):
        attended = multihead_attention(
            self.attention, query, forgetting, performance, blocked
        )
        x = self.norm1(query + self.dropout(attended))
        return self.norm2(x + self.dropout(self.ff(x)))


class ClusterKT(nn.Module):
    def __init__(self, num_skills, num_questions, config):
        super().__init__()
        d = config.d_model
        if d % 4 or d % config.n_heads:
            raise ValueError("d_model must be divisible by 4 and n_heads")
        self.heads = config.n_heads
        self.concept = nn.Embedding(num_skills + 1, d // 4, padding_idx=0)
        self.variation = nn.Embedding(num_skills + 1, 3 * d // 4, padding_idx=0)
        self.item_difficulty = nn.Embedding(num_questions, 1)
        self.response_variation = nn.Embedding(2, d // 4)
        self.spent = nn.Embedding(config.n_st + 2, d // 4, padding_idx=config.n_st + 1)
        self.elapsed = nn.Embedding(
            config.n_et + 2, d // 4, padding_idx=config.n_et + 1
        )
        self.clusters = OnlineClusters(config.cluster_size, d)
        self.forgetting = ForgettingAttention(
            d, self.heads, config.cluster_size, config.dropout
        )
        self.blocks = nn.ModuleList(
            PredictionBlock(d, self.heads, config.d_ff, config.dropout)
            for _ in range(config.n_blocks)
        )
        self.predict = nn.Linear(2 * d, 1)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.xavier_uniform_(module.weight)
                if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                    nn.init.zeros_(module.weight[module.padding_idx])

    def forward(self, skills, questions, answers, mask, spent, elapsed):
        ids = skills.reshape(*questions.shape, -1) + 1
        count = (ids > 0).sum(-1, keepdim=True).clamp_min(1)
        concept = self.concept(ids).sum(-2) / count
        variation = self.variation(ids).sum(-2) / count
        mu = self.item_difficulty(questions)
        exercise = torch.cat((concept, mu * variation), -1)
        # Eq. 10: time and correctness only enter the completed interaction.
        response = torch.cat(
            (
                concept * (1 + answers.unsqueeze(-1)),
                mu * self.response_variation(answers),
                self.spent(spent),
                self.elapsed(elapsed),
            ),
            -1,
        )
        indices, latest, performance, learning, loss = self.clusters(
            exercise, response, mask
        )
        # Fig. 2 retains the active center of every completed interaction.
        visible = mask[:, None, :].expand(-1, mask.size(1), -1).tril()
        forgetting = self.forgetting(
            exercise, performance, learning, indices, latest, visible
        )
        blocked = (~visible).repeat_interleave(self.heads, dim=0)
        # Padded queries need a finite softmax even for an entirely empty row.
        blocked.diagonal(dim1=1, dim2=2).fill_(False)
        state = learning
        for block in self.blocks:
            state = block(state, forgetting, performance, blocked)
        previous = F.pad(state[:, :-1], (0, 0, 1, 0))
        logits = self.predict(torch.cat((exercise, previous), -1)).squeeze(-1)
        return logits, loss
