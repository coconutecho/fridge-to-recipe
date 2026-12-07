import torch
from torch import nn


class RecipeTransformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, src_pad_idx, tgt_pad_idx,
                 d_model=256, num_heads=4, num_encoder_layers=3,
                 num_decoder_layers=3, dim_feedforward=1024, dropout=0.1,
                 max_src_length=32, max_tgt_length=256,
                 initialization='default'):
        super().__init__()
        self.src_pad_idx = src_pad_idx
        self.tgt_pad_idx = tgt_pad_idx
        self.d_model = d_model
        self.max_tgt_length = max_tgt_length
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=src_pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=tgt_pad_idx)
        self.src_position = nn.Embedding(max_src_length, d_model)
        self.tgt_position = nn.Embedding(max_tgt_length, d_model)
        self.dropout = nn.Dropout(dropout)
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=num_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward, dropout=dropout,
            batch_first=True)
        self.output_layer = nn.Linear(d_model, tgt_vocab_size)
        if initialization == 'xavier_normal':
            for p in self.transformer.parameters():
                if p.dim() > 1:
                    nn.init.xavier_normal_(p)

    def encode(self, src):
        x = self.src_embedding(src)
        positions = torch.arange(src.shape[1], device=src.device)
        x = self.dropout(x + self.src_position(positions))
        return self.transformer.encoder(x)

    def decode(self, tgt, memory):
        tgt_padding_mask = (tgt == self.tgt_pad_idx)
        tgt_mask = torch.triu(
            torch.ones(tgt.shape[1], tgt.shape[1], device=tgt.device), 1
        ).bool()
        x = self.tgt_embedding(tgt)
        positions = torch.arange(tgt.shape[1], device=tgt.device)
        x = self.dropout(x + self.tgt_position(positions))
        x = self.transformer.decoder(
            x, memory, tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask)
        return self.output_layer(x)

    def forward(self, src, tgt):
        memory = self.encode(src)
        return self.decode(tgt, memory)
