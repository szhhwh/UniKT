"""Bidirectional dynamic graph knowledge tracing (Ou et al., Sections 4.2-4.3)."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax


class BDGKTLayer(nn.Module):
    def __init__(self, dim, drop1, drop2):
        super().__init__()
        self.feature_dropout = nn.Dropout(drop1)
        self.attention_dropout = nn.Dropout(drop2)
        self.absolute = nn.Linear(2 * dim, dim)
        self.key = nn.Linear(3 * dim, dim, bias=False)
        self.query = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(2 * dim, dim, bias=False)
        self.initial = nn.Parameter(torch.empty(1, dim))
        self.perception = nn.Linear(2 * dim, dim)
        self.recurrent = nn.Linear(dim, dim, bias=False)
        self.acquisition = nn.Linear(dim, dim)
        self.gain = nn.Linear(2 * dim, dim)
        self.update = nn.Linear(2 * dim, dim)

    def update_questions(self, student, static, absolute, response, graph):
        # Eqs. 5-7: one softmax over the incoming edges of each question node.
        edges = graph["incoming"]
        dst = graph["destination"]
        source = student[graph["source"]]
        features = torch.cat((absolute[edges], response[edges]), -1)
        key = self.key(torch.cat((source, features), -1))
        query = self.query(absolute[edges])
        scores = (query * key).sum(-1) / math.sqrt(key.size(-1))
        weights = self.attention_dropout(softmax(scores, dst, num_nodes=static.size(0)))
        value = self.value(features) * weights[:, None]
        aggregate = value.new_zeros(static.shape).index_add_(0, dst, value)
        active = torch.zeros(static.size(0), dtype=torch.bool, device=static.device)
        active[dst] = True
        return torch.where(active[:, None], aggregate, static)

    def update_students(self, question, absolute, response, graph):
        # Split W5 into an edge projection and a recurrent projection (Eq. 8).
        edges = graph["history"]
        context = self.perception(
            torch.cat((question[graph["edge_question"]], absolute), -1)
        )
        state = self.initial.expand(edges.size(0), -1)
        # Gather once. Index -1 selects an inert row even in an empty subgraph.
        contexts = F.pad(context, (0, 0, 0, 1))[edges]
        answers = F.pad(response, (0, 0, 0, 1))[edges]
        for t in range(edges.size(1)):
            valid = edges[:, t] >= 0
            perception = contexts[:, t] + self.recurrent(state)
            answer = answers[:, t]
            gain = self.gain(torch.cat((perception, answer), -1)).sigmoid()
            acquired = self.acquisition(perception).tanh() * gain
            retain = self.update(torch.cat((state, answer), -1)).sigmoid()
            state = torch.where(
                valid[:, None], retain * state + (1 - retain) * acquired, state
            )
        return state

    def forward(self, student, question, static, features, response, graph):
        absolute = self.absolute(features)
        # Both directions read the same previous layer, as in Eqs. 6 and 8.
        return (
            self.update_students(
                self.feature_dropout(question), absolute, response, graph
            ),
            self.update_questions(
                self.feature_dropout(student), static, absolute, response, graph
            ),
        )


class BDGKT(nn.Module):
    def __init__(self, num_students, num_questions, num_skills, config):
        super().__init__()
        dim = config.hidden_dim
        self.student = nn.Embedding(num_students, dim)
        self.question = nn.Embedding(num_questions, dim)
        self.skill = nn.Embedding(num_skills, dim)
        self.response = nn.Embedding(2, dim)
        self.layers = nn.ModuleList(
            BDGKTLayer(dim, config.drop1, config.drop2) for _ in range(config.layer_num)
        )
        self.student_agg = nn.Linear((config.layer_num + 1) * dim, dim)
        self.question_agg = nn.Linear((config.layer_num + 1) * dim, dim)
        self.knowledge = nn.Linear(dim, num_skills)
        self.relative = nn.Linear(dim, num_skills)
        self.fusion = nn.Linear(2 * num_skills, num_skills)
        self.difficulty = nn.Linear(dim, num_skills)
        for weight in self.parameters():
            if weight.dim() > 1:
                nn.init.xavier_normal_(weight, gain=nn.init.calculate_gain("relu"))

    def forward(self, blocks):
        inputs = blocks[0]
        skills = inputs["target_skills"]
        batch = skills.size(0)
        student = self.student(inputs["students"])
        static = question = self.question(inputs["questions"])
        students, questions = [], []
        for layer, graph in zip(self.layers, blocks, strict=True):
            students.append(student[:batch])
            questions.append(question[graph["target_index"]])
            response = self.response(graph["responses"])
            ids = graph["skills"]
            present = ids >= 0
            skill = (self.skill(ids.clamp_min(0)) * present.unsqueeze(-1)).sum(
                1
            ) / present.sum(1, keepdim=True).clamp_min(1)
            features = torch.cat((static[graph["edge_question"]], skill), -1)
            static = static[graph["output_question"]]
            student, question = layer(
                student, question, static, features, response, graph
            )
        students.append(student)
        questions.append(question)

        knowledge = self.knowledge(self.student_agg(torch.cat(students, -1))).sigmoid()
        relative = self.relative(self.question_agg(torch.cat(questions, -1))).sigmoid()
        factor = self.fusion(torch.cat((knowledge, 1 - relative), -1)).sigmoid()
        difficulty = self.difficulty(static).sigmoid()
        prob = (1.702 * 5 * (factor - difficulty)).sigmoid()
        valid = skills >= 0
        return (prob.gather(1, skills.clamp_min(0)) * valid).sum(-1) / valid.sum(
            -1
        ).clamp_min(1)
