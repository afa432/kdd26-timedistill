"""KAN student for TimeDistill (kdd26 project addition).

Same skeleton as DMLP: decomposition into seasonal/trend branches, normalization, BatchNorm and a
linear forecasting head. Only the first layer of each branch (seq_len -> d_model) changes: the
Linear + ReLU pair becomes one KAN layer. The input stays the raw 720-step window, so the
comparison is KAN vs. MLP with nothing else changed. Use --d_model to match the parameter count
to DMLP; run.py prints it.

KANLinear follows efficient-kan (Blealtan, MIT licence):
    y = W_b @ silu(x) + W_s @ B(x)
where B(x) holds cubic B-spline bases on a fixed grid.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Autoformer_EncDec import series_decomp
from layers.StandardNorm import Normalize


class KANLinear(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3,
                 grid_range=(-3.0, 3.0), scale_noise=0.1, scale_base=1.0, scale_spline=1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0])
        self.register_buffer("grid", grid.expand(in_features, -1).contiguous())

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, grid_size + spline_order))
        self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))
        self.scale_noise, self.scale_base, self.scale_spline = scale_noise, scale_base, scale_spline
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            nn.init.uniform_(self.spline_weight, -self.scale_noise / self.grid_size, self.scale_noise / self.grid_size)
            nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)

    def b_splines(self, x):
        # x: [N, in] -> [N, in, grid_size + spline_order]
        grid = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = ((x - grid[:, :-(k + 1)]) / (grid[:, k:-1] - grid[:, :-(k + 1)]) * bases[:, :, :-1]) + \
                    ((grid[:, k + 1:] - x) / (grid[:, k + 1:] - grid[:, 1:(-k)]) * bases[:, :, 1:])
        return bases.contiguous()

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * self.spline_scaler.unsqueeze(-1)

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, self.in_features)
        base = F.linear(F.silu(x), self.base_weight)
        spline = F.linear(self.b_splines(x).view(x.size(0), -1),
                          self.scaled_spline_weight.view(self.out_features, -1))
        return (base + spline).reshape(*shape[:-1], self.out_features)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.configs = configs
        self.decompsition = series_decomp(configs.moving_avg)

        grid = getattr(configs, 'kan_grid', 5)
        order = getattr(configs, 'kan_order', 3)
        self.kan_seasonal = KANLinear(self.seq_len, self.d_model, grid_size=grid, spline_order=order)
        self.kan_trend = KANLinear(self.seq_len, self.d_model, grid_size=grid, spline_order=order)
        self.head_seasonal = nn.Linear(self.d_model, self.pred_len)
        self.head_trend = nn.Linear(self.d_model, self.pred_len)

        self.revin_layer = Normalize(num_features=configs.enc_in, affine=True, subtract_last=False)
        self.bn1 = nn.BatchNorm1d(configs.enc_in)
        self.bn2 = nn.BatchNorm1d(configs.enc_in)

    def encoder(self, x):
        if self.configs.norm == 'non-stationary':
            means = x.mean(1, keepdim=True).detach()
            x = x - means
        elif self.configs.norm == 'revin':
            x = self.revin_layer(x, 'norm')
        features = []

        seasonal_init, trend_init = self.decompsition(x)
        x_seasonal = self.kan_seasonal(seasonal_init.permute(0, 2, 1))   # [B, C, d_model]
        x_trend = self.kan_trend(trend_init.permute(0, 2, 1))
        features.append(x_seasonal + x_trend)                             # same feature slot as DMLP (features[-2])

        x = self.head_seasonal(self.bn1(x_seasonal)) + self.head_trend(self.bn2(x_trend))
        features.append(x)

        x = x.permute(0, 2, 1)
        if self.configs.norm == 'non-stationary':
            x = x + means
        elif self.configs.norm == 'revin':
            x = self.revin_layer(x, 'denorm')
        return x, features

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        dec_out, features = self.encoder(x_enc)
        return dec_out[:, -self.pred_len:, :], features
