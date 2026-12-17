"""Time-bounded sampling of BDGKT student-question subgraphs (Algorithm 1)."""

import numpy as np
import torch
from torch.utils.data import Dataset

from utils.core import get_logger
from utils.model_data import BaseModelData, QuestionModelData
from utils.model_data.packed_sequences import SequencePartition

logger = get_logger(__name__)


def _window_counts(question, response, sequence, train, size, num_questions):
    """Count Q union QR for windows ending at training events, including repeats."""
    n = len(question)
    key = sequence * num_questions + question
    stop = np.searchsorted(sequence, sequence, side="right")
    difference = np.zeros(n + 1, dtype=np.int64)

    def add_tokens(rows):
        # Each occurrence represents its token until it expires or is replaced.
        order = rows[np.argsort(key[rows], kind="stable")]
        next_row = stop.copy()
        same = key[order[:-1]] == key[order[1:]]
        next_row[order[:-1][same]] = order[1:][same]
        difference[rows] += 1
        np.subtract.at(difference, np.minimum(next_row[rows], rows + size), 1)
        return next_row

    following = add_tokens(train)
    # Eq. 3 maps correct answers to q itself. Only errors add a second token.
    following_error = add_tokens(train[response[train] == 0])
    return difference[:-1].cumsum(), following, following_error


class BDGKTDataset(Dataset):
    """Store events and a training-only inverted index. Expand graphs per batch."""

    def __init__(self, seq, fold, num_questions, config):
        self.layers = config.layer_num
        self.ls = config.question_max_length
        self.lq = config.student_max_length
        self.lt = (
            config.target_max_length
            if config.target_max_length is not None
            else self.ls
        )
        if self.layers < 1:
            raise ValueError("BDGKT needs at least one propagation layer")
        if self.lt < self.ls or min(self.ls, self.lq) < 1:
            raise ValueError("BDGKT requires l_t >= l_s >= 1 and l_q >= 1")
        self.num_questions = num_questions
        valid = seq.mask
        sequence, position = np.nonzero(valid)
        self.targets = np.flatnonzero(position > 0)
        self.folds = seq.fold[sequence[self.targets]]
        self.begin = np.searchsorted(sequence, sequence)
        self.user = seq.user[sequence].astype(np.int64)
        self.question = seq.question[valid]
        self.response = seq.response[valid]
        self.skills = seq.skills[valid]
        self.available = seq.features["timestamp"][valid].astype(np.int64, copy=False)
        # Only use timestamps from the observed prefix.
        self.cutoff = self.available[self.targets - 1]
        train = seq.partition(fold).train
        rows = np.flatnonzero(np.isin(sequence, train))
        self.counts, self.next_question, self.next_error = _window_counts(
            self.question, self.response, sequence, rows, self.ls, num_questions
        )
        self.train = rows[np.lexsort((-self.user[rows], self.available[rows]))]
        self.train_time = self.available[self.train]
        self.num_students = int(self.user.max()) + 1
        self.stride = len(self.train) + 1
        posting_key = self.question[self.train] * self.stride + np.arange(
            len(self.train)
        )
        self.postings = np.argsort(posting_key)
        self.keys = posting_key[self.postings]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return index

    def _select(self, targets, history, cutoff):
        """Rank each distinct candidate by the two windows at the same cutoff."""
        b = len(targets)
        sample, slot = np.nonzero(history >= 0)
        rows = history[sample, slot]
        # The target contributes only q. No answer edge or reaction is fabricated.
        sample = np.r_[sample, np.arange(b)]
        questions = np.r_[self.question[rows], self.question[targets]]
        wrong = np.r_[self.response[rows] == 0, np.zeros(b, dtype=bool)]
        keys, inv = np.unique(
            sample * self.num_questions + questions, return_inverse=True
        )
        owner, question = np.divmod(keys, self.num_questions)
        errors = np.zeros(len(keys), dtype=bool)
        np.logical_or.at(errors, inv, wrong)
        own_size = np.bincount(owner, weights=1 + errors, minlength=b)

        # Intersect sorted per-question postings with the visible training prefix.
        left = np.searchsorted(self.keys, question * self.stride)
        limit = np.searchsorted(self.train_time, cutoff)
        right = np.searchsorted(self.keys, question * self.stride + limit[owner])
        # Bound the temporary posting and student tables independently of the
        # training batch size. Each query is still ranked against all its peers.
        lengths = right - left
        work = np.bincount(owner, weights=lengths) + self.num_students
        chunks = np.flatnonzero(np.diff(work.cumsum() // 250_000)) + 1
        selected = []
        for batch in np.split(np.arange(b), chunks):
            lo, hi = np.searchsorted(owner, [batch[0], batch[-1] + 1])
            window = slice(lo, hi)
            selected.append(
                self._rank(
                    targets,
                    owner[window],
                    errors[window],
                    own_size,
                    lengths[window],
                    right[window],
                )
            )
        return tuple(np.concatenate(parts) for parts in zip(*selected, strict=True))

    def _rank(self, targets, owner, errors, own_size, lengths, right):
        group = np.repeat(np.arange(len(owner)), lengths)
        start = lengths.cumsum() - lengths
        rank = self.postings[(right + start)[group] - 1 - np.arange(len(group))]
        rows = self.train[rank]
        sample = owner[group]
        peer = self.user[rows]
        pair = (sample - owner[0]) * self.num_students + peer
        last = np.full(
            (owner[-1] - owner[0] + 1) * self.num_students, -1, dtype=np.int64
        )
        np.maximum.at(last, pair, rank)
        end = self.train[last[pair]]
        visible = (
            (peer != self.user[targets[sample]])
            & (rows >= np.maximum(self.begin[end], end - self.ls + 1))
            & (rows <= end)
        )

        # Count common tokens directly in the postings, once per peer and token.
        distinct = visible & (self.next_question[rows] > end)
        error = (
            visible
            & errors[group]
            & (self.response[rows] == 0)
            & (self.next_error[rows] > end)
        )
        overlap = np.bincount(pair[distinct], minlength=len(last))
        np.add.at(overlap, pair[error], 1)
        group, rows, end = group[distinct], rows[distinct], end[distinct]
        common = overlap[pair[distinct]]
        score = common / (own_size[owner[group]] + self.counts[end] - common)
        # Postings already break ties by recency, then student ID.
        # Every candidate has positive overlap. Each group thus occupies its
        # own interval [g-1, g) and one stable sort suffices for both keys.
        order = np.argsort(group - score, kind="stable")
        counts = np.bincount(group, minlength=len(owner))
        starts = counts.cumsum() - counts
        chosen = order[np.arange(len(order)) - starts[group[order]] < self.lq]
        return owner[group[chosen]], end[chosen], rows[chosen]

    def sample(self, batch):
        """Build disjoint graphs with compact student and question indices."""
        batch = np.asarray(batch)
        targets = self.targets[batch]
        size = len(batch)
        offsets = np.arange(self.lt - 1, -1, -1)
        own = targets[:, None] - 1 - offsets
        own[own < self.begin[targets, None]] = -1
        owner, ends, selected = self._select(
            targets, own[:, -self.ls :], self.cutoff[batch]
        )
        # A student picked for several questions has a single third-order window.
        keys, slot = np.unique(owner * len(self.user) + ends, return_inverse=True)
        graph, peer_end = np.divmod(keys, len(self.user))
        peer = peer_end[:, None] - offsets
        peer[(peer < self.begin[peer_end, None]) | (offsets >= self.ls)] = -1
        windows = np.vstack((own, peer))
        students = np.r_[self.user[targets], self.user[peer_end]]
        student_graph = np.r_[np.arange(size), graph]
        student, step = np.nonzero(windows >= 0)
        event = windows[student, step]
        history = np.full_like(windows, -1)
        history[student, step] = np.arange(len(event))
        graph_ids = student_graph[student]
        root = student < size
        # Algorithm 1, lines 18-21: extended items are private to the root,
        # even when the same ID also appears in a peer's window.
        extended = root & (step < self.lt - self.ls)
        question_keys = np.r_[
            np.arange(size) * self.num_questions + self.question[targets],
            (graph_ids + extended * size) * self.num_questions + self.question[event],
        ]
        nodes, inverse = np.unique(question_keys, return_inverse=True)
        target_index, question = inverse[:size], inverse[size:]

        # S->Q is top-k on first-order items. Q->S keeps the full time sequence.
        first = np.zeros(len(nodes), dtype=bool)
        first[target_index] = True
        first[question[root]] = True
        sends = (~first[question]) | (root & (question != target_index[graph_ids]))
        sends[history[size + slot, self.lt - 1 - (ends - selected)]] = True
        return {
            "labels": self.response[targets],
            "target_index": target_index,
            "target_skills": self.skills[targets],
            "students": students,
            "questions": nodes % self.num_questions,
            "history": history,
            "edge_student": student,
            "edge_question": question,
            "responses": self.response[event],
            "skills": self.skills[event],
            "incoming": np.flatnonzero(sends),
        }

    def collate(self, batch):
        graph = self.sample(batch)
        layers = _propagation_blocks(graph, self.layers)
        return torch.from_numpy(graph["labels"]), layers


def _propagation_blocks(graph, depth):
    """Trace dependencies backwards, retaining every path to either prediction node."""
    root = np.arange(len(graph["labels"]))
    target = graph["target_index"]
    student, question = graph["edge_student"], graph["edge_question"]
    students, questions = root, target
    blocks = []
    for _ in range(depth):
        # TSEN needs every attempt of an active student. SAA needs only the
        # incoming edges of active questions, including the pending question.
        history = graph["history"][students]
        selected = np.zeros(len(graph["questions"]), dtype=bool)
        selected[questions] = True
        incoming = graph["incoming"]
        incoming = incoming[selected[question[incoming]]]
        active = np.zeros(len(student) + 1, dtype=bool)
        active[history] = True
        active[incoming] = True
        edges = np.flatnonzero(active[:-1])
        remap = np.full(len(active), -1, dtype=np.int64)
        remap[edges] = np.arange(len(edges))

        # Both root nodes also feed the cross-layer concatenation (Eqs. 14-15).
        sources = np.unique(np.r_[root, student[incoming]])
        selected[question[edges]] = True
        items = np.flatnonzero(selected)
        block = {
            "history": remap[history],
            "incoming": remap[incoming],
            "source": np.searchsorted(sources, student[incoming]),
            "destination": np.searchsorted(questions, question[incoming]),
            "edge_question": np.searchsorted(items, question[edges]),
            "output_question": np.searchsorted(items, questions),
            "target_index": np.searchsorted(items, target),
            "responses": graph["responses"][edges],
            "skills": graph["skills"][edges],
        }
        blocks.append(block)
        students, questions = sources, items
    blocks[-1].update(
        students=graph["students"][students],
        questions=graph["questions"][questions],
        target_skills=graph["target_skills"],
    )
    return [
        {name: torch.from_numpy(value) for name, value in block.items()}
        for block in reversed(blocks)
    ]


class BDGKTModelData(QuestionModelData):
    @BaseModelData.disk_cache("prefix_subgraphs")
    def prepare_data(self, rc):
        seq = self.load_sequences(required=("timestamp",))
        dataset = BDGKTDataset(
            seq,
            rc.data.fold,
            self.data_src.get_metadata("num_questions"),
            rc.model,
        )
        split = SequencePartition.from_folds(dataset.folds, rc.data.fold, seq.num_folds)
        return split.apply(dataset)
