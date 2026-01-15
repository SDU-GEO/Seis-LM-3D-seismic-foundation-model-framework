import torch
from torch import nn
import numpy as np
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.MoE import MoeAttentionLayer
from layers.Embed import PatchEmbedding


NORM_LAYERS = {'bn': nn.BatchNorm2d, 'in': nn.InstanceNorm2d, 'ln': nn.LayerNorm}

class ConvBlock(nn.Module):
    def __init__(self, in_fea, out_fea, kernel_size=3, stride=1, padding=1, norm='bn', relu_slop=0.2, dropout=None):
        super(ConvBlock, self).__init__()
        layers = [nn.Conv2d(in_channels=in_fea, out_channels=out_fea, kernel_size=kernel_size, stride=stride,
                            padding=padding)]
        if norm in NORM_LAYERS:
            layers.append(NORM_LAYERS[norm](out_fea))
        layers.append(nn.LeakyReLU(relu_slop, inplace=True))
        if dropout:
            layers.append(nn.Dropout2d(0.8))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class DeconvBlock(nn.Module):
    def __init__(self, in_fea, out_fea, kernel_size=2, stride=2, padding=0, output_padding=0, norm='bn'):
        super(DeconvBlock, self).__init__()
        layers = [nn.ConvTranspose2d(in_channels=in_fea, out_channels=out_fea, kernel_size=kernel_size, stride=stride,
                                     padding=padding, output_padding=output_padding)]
        if norm in NORM_LAYERS:
            layers.append(NORM_LAYERS[norm](out_fea))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class ConvBlock_Tanh(nn.Module):
    def __init__(self, in_fea, out_fea, kernel_size=3, stride=1, padding=1, norm='bn'):
        super(ConvBlock_Tanh, self).__init__()
        layers = [nn.Conv2d(in_channels=in_fea, out_channels=out_fea, kernel_size=kernel_size, stride=stride,
                            padding=padding)]
        if norm in NORM_LAYERS:
            layers.append(NORM_LAYERS[norm](out_fea))
        layers.append(nn.Tanh())
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class CNN(nn.Module):
    def __init__(self, configs, dim1=32, dim2=64, dim3=128, dim4=256, dim5=512, sample_spatial=1.0, **kwargs):
        super(CNN, self).__init__()
        self.configs = configs
        self.convblock1 = ConvBlock(350, 64, kernel_size=3, stride=1, padding=1)
        self.convblock2 = ConvBlock(64, 128, kernel_size=3, stride=2, padding=1)
        self.convblock3 = ConvBlock(128, 128, kernel_size=3, stride=1, padding=1)
        self.convblock4 = ConvBlock(128, 256, kernel_size=3, stride=2, padding=1)
        self.convblock5 = ConvBlock(256, 256, kernel_size=3, stride=1, padding=1)
        self.convblock6 = ConvBlock(256, 512, kernel_size=3, stride=2, padding=1)

        # Bottleneck
        self.bottleneck1 = ConvBlock(512, 512, kernel_size=3, stride=1, padding=1)
        self.bottleneck2 = ConvBlock(512, 512, kernel_size=3, stride=1, padding=1)

        # Decoder / Upsampling
        self.deconv1 = DeconvBlock(512, 256, kernel_size=4, stride=2, padding=1)
        self.deconv2 = ConvBlock(256, 256)
        self.deconv3 = DeconvBlock(256, 128, kernel_size=4, stride=2, padding=1)
        self.deconv4 = ConvBlock(128, 128)
        self.deconv5 = DeconvBlock(128, 64, kernel_size=4, stride=2, padding=1)
        self.deconv6 = ConvBlock(64, 64)

        # Final adjustment to (70, 70)
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=1),  # Output 1 channel
            nn.Upsample(size=(70, 70), mode='bilinear', align_corners=False)
        )

    def forward(self, x):
        # Encoder Part
        x = self.convblock1(x)
        x = self.convblock2(x)
        x = self.convblock3(x)
        x = self.convblock4(x)
        x = self.convblock5(x)
        x = self.convblock6(x)

        x = self.bottleneck1(x)
        x = self.bottleneck2(x)

        x = self.deconv1(x)
        x = self.deconv2(x)
        x = self.deconv3(x)
        x = self.deconv4(x)
        x = self.deconv5(x)
        x = self.deconv6(x)

        x = self.final_conv(x)
        x = x.squeeze(1)
        return x


class residual_layer(nn.Module):
    def __init__(self, input_feature, output_feature):
        super().__init__()
        self.linear = nn.Linear(input_feature, output_feature)
        self.bn = nn.BatchNorm1d(output_feature)

    def forward(self, x):
        x = self.linear(x)
        x = x.permute(0, 2, 1)
        x = self.bn(x)
        x = x.permute(0, 2, 1)
        return x


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, nf)
        self.linear2 = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return x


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


class outputprojection(nn.Module):
    def __init__(self, input, target, head_dropout=0.1):
        super().__init__()
        self.input = input
        self.target = target

        self.linear = nn.Linear(input, input * 10)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(input * 10, self.target)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.linear(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.dropout(x)

        return x


class Model(nn.Module):

    def __init__(self, configs):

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
        # self.head_nf = configs.d_model * int((configs.seq_len - self.patch_len) / self.stride + 2)
        # self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len, head_dropout=configs.dropout)
        self.res = residual_layer(configs.d_model, configs.d_model)
        # self.nnnn = configs.n_sensor * configs.n_seis
        # self.geo = geo_layer(self.nnnn, configs.pred_len, configs.dropout)

        self.cnn = CNN(configs)


    def forward(self, x_enc):
        x_enc = x_enc.permute(0, 1, 3, 2)
        x_enc = x_enc.contiguous().view(x_enc.size(0), x_enc.size(1) * x_enc.size(2), x_enc.size(3))
        patch_eb, n_vars = self.patch_embedding(x_enc)
        enc_out, attns = self.encoder(patch_eb)
        enc_out = enc_out + self.res(patch_eb)
        enc_out = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # linear
        # linear_out = self.head(enc_out)
        # linear_out = linear_out.permute(0, 2, 1)
        # linear_out = self.geo(linear_out)
        # cnn_out
        cnn_out = self.cnn(enc_out)
        # sum
        out = cnn_out # + linear_out

        return out

