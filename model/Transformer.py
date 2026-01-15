import torch
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding


class geo_layer(nn.Module):
    def __init__(self, n_vars, target, head_dropout=0.1):
        super().__init__()
        self.n_vars = n_vars
        self.target = target

        self.linear = nn.Linear(n_vars, n_vars*2)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(n_vars*2, self.target)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.linear(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)

        return x

# class out_layer(nn.Module):
#     """ 卷积结构的专家模型 """
#
#     def __init__(self, n_embd, pred, kernel_size=3, dropout=0.1):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Conv1d(n_embd, 2 * pred, kernel_size, padding=1),  # 输入通道到2倍输出通道的卷积
#             nn.ReLU(),
#             nn.Conv1d(2 * pred, pred, kernel_size, padding=1),  # 2倍输出通道回到输入通道的卷积
#             nn.Dropout(dropout)
#         )
#
#     def forward(self, x):
#         return self.net(x)

class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, nf*2)
        self.linear2 = nn.Linear(nf*2, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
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
        super(Model,self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        padding = self.stride

        # patching and embedding
        self.patch_embedding = PatchEmbedding(configs.d_model, self.patch_len, self.stride, padding, configs.dropout)

        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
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


        self.nnnn = configs.n_sensor * configs.n_seis
        self.geo = geo_layer(self.nnnn, configs.pred_len, configs.dropout)

        # self.aa = configs.n_seis * configs.n_sensor
        # self.conv_out = out_layer(configs.d_model, configs.pred_len)


    def forecast(self, x_enc):
        # Normalization from Non-stationary Transformer
        # means = x_enc.mean(1, keepdim=True).detach()
        # x_enc = x_enc - means
        # stdev = torch.sqrt(
        #     torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        # x_enc /= stdev

        # do patching and embedding
        # x_enc = x_enc.permute(0, 2, 1)
        # u: [bs * nvars x patch_num x d_model]

        # print(x_enc.shape)

        enc_out, n_vars = self.patch_embedding(x_enc)

        # Encoder
        # z: [bs * nvars x patch_num x d_model]
        enc_out, attns = self.encoder(enc_out)
        # z: [bs x nvars x patch_num x d_model]
        enc_out = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        # enc_out = enc_out.permute(0, 3, 1, 2)

        # exit(1)

        # print(enc_out.shape)
        # print(self.head_nf)
        # exit(1)


        # Decoder
        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        # De-Normalization from Non-stationary Transformer
        # dec_out = dec_out * \
        #           (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        # dec_out = dec_out + \
        #           (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def forward(self, x_enc):
        x_enc = x_enc.permute(0, 1, 3, 2)
        # print(data.shape)
        x_enc = x_enc.contiguous().view(x_enc.size(0), x_enc.size(1) * x_enc.size(2), x_enc.size(3))
        # x_enc = x_enc.permute(0, 2, 1)
        dec_out = self.forecast(x_enc)
        # geo_out = self.geo(dec_out[:, -self.pred_len:, :]).unsqueeze(1)

        # print(dec_out.shape)
        # geo_out = self.geo(dec_out[:, -self.pred_len:, :])
        geo_out = self.geo(dec_out)
        # pred = self.conv_out(geo_out)
        # pred = pred.permute(0, 2, 1)
        # pred = self.conv_out(pred)
        # return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        return geo_out