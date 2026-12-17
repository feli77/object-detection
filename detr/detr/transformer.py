from copy import deepcopy

import torch
from torch import Tensor, nn


class EncoderLayer(nn.TransformerEncoderLayer):
    def forward(self, source: Tensor, position: Tensor, padding_mask: Tensor) -> Tensor:
        # 空间位置只加入 Q 和 K，V 仍然是图像特征。
        query_key = source + position
        attended = self.self_attn(
            query_key, query_key, source, key_padding_mask=padding_mask, need_weights=False
        )[0]
        source = self.norm1(source + self.dropout1(attended))
        feedforward = self.linear2(self.dropout(self.activation(self.linear1(source))))
        return self.norm2(source + self.dropout2(feedforward))


class DecoderLayer(nn.TransformerDecoderLayer):
    def forward(
        self, objects: Tensor, memory: Tensor, queries: Tensor, position: Tensor, padding_mask: Tensor
    ) -> Tensor:
        # 所有 object queries 并行解码，彼此之间可以做自注意力。
        query_key = objects + queries
        attended = self.self_attn(query_key, query_key, objects, need_weights=False)[0]
        objects = self.norm1(objects + self.dropout1(attended))

        attended = self.multihead_attn(
            objects + queries, memory + position, memory,
            key_padding_mask=padding_mask, need_weights=False,
        )[0]
        objects = self.norm2(objects + self.dropout2(attended))
        feedforward = self.linear2(self.dropout(self.activation(self.linear1(objects))))
        return self.norm3(objects + self.dropout3(feedforward))


class Transformer(nn.Module):
    def __init__(self, hidden_dim: int = 256) -> None:
        super().__init__()
        encoder_layer = EncoderLayer(hidden_dim, 8, batch_first=True)
        decoder_layer = DecoderLayer(hidden_dim, 8, batch_first=True)
        self.encoder = nn.ModuleList(deepcopy(encoder_layer) for _ in range(6))
        self.decoder = nn.ModuleList(deepcopy(decoder_layer) for _ in range(6))
        self.decoder_norm = nn.LayerNorm(hidden_dim)
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(self, source: Tensor, padding_mask: Tensor, queries: Tensor, position: Tensor) -> Tensor:
        # 每个空间格点对应一个 token，[B, C, H, W] → [B, HW, C]。
        memory = source.flatten(2).transpose(1, 2)
        position = position.flatten(2).transpose(1, 2)
        padding_mask = padding_mask.flatten(1)
        for layer in self.encoder:
            memory = layer(memory, position, padding_mask)

        # queries 是可学习的位置向量，decoder 的内容向量从全零开始。
        queries = queries.unsqueeze(0).expand(memory.shape[0], -1, -1)
        objects = torch.zeros_like(queries)
        states = []
        for layer in self.decoder:
            objects = layer(objects, memory, queries, position, padding_mask)
            states.append(self.decoder_norm(objects))
        return torch.stack(states)  # [6, B, num_queries, C]，供逐层监督。
