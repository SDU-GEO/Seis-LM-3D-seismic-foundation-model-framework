import torch
from torch import nn
import numpy as np
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.MoE import MoeAttentionLayer
from layers.Embed import PatchEmbedding
# from layers.conv import ConvNet, MultiLayerConv2DNet
# from layers.Selector import batch_find, graph_generator
# from layers.Grahp_conv import GraphLayer, SimpleGCN
# from torch_geometric.utils.convert import from_networkx


class geo_layer(nn.Module):
    def __init__(self, n_vars, target, head_dropout=0.1):
        super().__init__()
        self.n_vars = n_vars
        self.target = target

        self.linear = nn.Linear(n_vars, n_vars * 2)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(n_vars * 2, self.target)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.linear(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)

        return x


class residual_layer(nn.Module):
    def __init__(self, input_feature, output_feature):
        super().__init__()
        self.linear = nn.Linear(input_feature, output_feature)
        self.bn = nn.BatchNorm1d(output_feature)

    def forward(self, x):
        # print(x.shape)
        x = self.linear(x)
        x = x.permute(0, 2, 1)
        x = self.bn(x)
        x = x.permute(0, 2, 1)
        return x


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, 2*nf)
        self.linear2 = nn.Linear(2*nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return x


class Model(nn.Module):

    def __init__(self, configs):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.num_blocks = configs.blocks
        self.d_model = configs.d_model
        self.n_seis = configs.n_seis
        self.n_sensor = configs.n_sensor
        self.block_width = 2
        padding = self.stride

        # patching and embedding
        self.patch_embedding = PatchEmbedding(
            configs.d_model, self.patch_len, self.stride, padding, configs.dropout)

        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    MoeAttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

        # Prediction Head
        self.head_nf = configs.d_model * int((configs.seq_len - self.patch_len) / self.stride + 2)
        self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len, head_dropout=configs.dropout)
        self.res = residual_layer(configs.d_model, configs.d_model)
        self.nnnn = configs.n_sensor * configs.n_seis
        self.geo = geo_layer(self.nnnn, configs.pred_len, configs.dropout)


    def forward(self, x_enc):
        x_enc = x_enc.permute(0, 1, 3, 2)
        x_enc = x_enc.contiguous().view(x_enc.size(0),x_enc.size(1) * x_enc.size(2),x_enc.size(3))
        patch_eb, n_vars = self.patch_embedding(x_enc)
        enc_out, attns = self.encoder(patch_eb)
        enc_out = enc_out + self.res(patch_eb)
        enc_out = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = self.head(enc_out)
        enc_out = enc_out.permute(0, 2, 1)
        enc_out = self.geo(enc_out)

        return enc_out

