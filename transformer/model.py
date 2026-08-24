
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import math
from sklearn.model_selection import train_test_split
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from math import sqrt

class Model(nn.Module):
    """
    Vanilla Transformer with O(L^2) complexity
    """
    def __init__(self, pred_len=1, output_attention=False, enc_in=None, dec_in=1, c_out=1, d_model=512, embed='fixed',
                 freq='h', dropout=0.0, factor=5, n_heads=8, d_ff=512, activation='gelu', e_layers=3, d_layers=2):
        super(Model, self).__init__()
        if enc_in is None:
            raise ValueError("enc_in must be provided")
        self.pred_len = pred_len
        self.output_attention = output_attention

        # Embedding
        self.enc_embedding = DataEmbedding(enc_in, d_model, embed, freq,
                                           dropout)
        self.dec_embedding = DataEmbedding(dec_in, d_model, embed, freq,
                                           dropout)
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, factor, attention_dropout=dropout,
                                      output_attention=output_attention), d_model, n_heads),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation
                ) for l in range(e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        FullAttention(True, factor, attention_dropout=dropout, output_attention=False),
                        d_model, n_heads),
                    AttentionLayer(
                        FullAttention(False, factor, attention_dropout=dropout, output_attention=False),
                        d_model, n_heads),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for l in range(d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model),
            projection=nn.Linear(d_model, c_out, bias=True)
        )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):

        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)

        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        dec_out = self.decoder(dec_out, enc_out, x_mask=dec_self_mask, cross_mask=dec_enc_mask)

        if self.output_attention:
            return dec_out[:, -self.pred_len:, :], attns
        else:
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        
class TransformerModel(nn.Module):
    def __init__(self, num_features, seq_len, d_model, nhead, num_layers, output_size):
        super(TransformerModel, self).__init__()

        self.num_features = num_features
        self.seq_len = seq_len
        self.d_model = d_model

        # Input projection: (num_features, seq_len) -> (num_features, d_model)
        self.input_proj = nn.Linear(seq_len, d_model)

        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, num_features, d_model) * 0.1)

        # Transformer encoder
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 4,
                dropout=0.1,
                activation='relu',
                batch_first=True
            ),
            num_layers=num_layers
        )

        # Output projection
        self.output_proj = nn.Linear(d_model, output_size)

    def forward(self, x, xt, dec_y, yt):
        """
        Args:
            x: (batch_size, num_features, seq_len)
            xt: (batch_size, 3, seq_len) - time features
            dec_y: (batch_size, 1, seq_len) - decoder input
            yt: (batch_size, 3, seq_len) - time features for decoder
        Returns:
            (batch_size, 1, seq_len) - predictions
        """
        # x: (batch_size, num_features, seq_len)
        # Project seq_len dimension to d_model
        x = self.input_proj(x)  # (batch_size, num_features, d_model)

        # Add positional encoding
        x = x + self.pos_encoding

        # Pass through transformer
        x = self.transformer(x)  # (batch_size, num_features, d_model)

        # Project to output size
        x = self.output_proj(x)  # (batch_size, num_features, output_size)

        # Take mean across features or use specific feature
        x = x.mean(dim=1, keepdim=True)  # (batch_size, 1, output_size)

        return x
