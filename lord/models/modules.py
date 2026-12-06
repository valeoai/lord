import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from einops import rearrange

from .lss_bev import BevEncode, Up  # noqa: F401  (their import path in earlier checkpoints)


class Preprocessing:
    """ImageNet mean / std normalisation of float [0, 1] images."""
    def __init__(self):
        super().__init__()
        self.preprocessing_img = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def __call__(self, image):
        return self.preprocessing_img(image)


def make_local_bev_grid(h, w, size):
    """
    Create a local BEV grid in homogeneous coordinates.

    Args:
        h, w: Grid resolution (height, width)
        size: Physical size in meters

    Returns:
        grid: (H, W, 4) tensor with [x, y, z, 1] coordinates
    """
    # Create a grid from -size/2 to +size/2
    ys = torch.linspace(-size/2, size/2, h)
    xs = torch.linspace(-size/2, size/2, w)

    # 'ij' indexing matches matrix [row, col]
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')

    # Z is zero (flat ground assumption)
    grid_z = torch.zeros_like(grid_x)
    ones = torch.ones_like(grid_x)

    # Stack to shape (H, W, 4) -> [x, y, z, 1] for matrix multiplication
    return torch.stack([grid_x, grid_y, grid_z, ones], dim=-1)


class GlobalBEVQueryGeneratorMLP(nn.Module):
    def __init__(self,
                 bev_size=(256, 256),
                 bev_fov=((-64, 64), (-64, 64)),
                 embed_dim=256,
                 hidden_dim=512,
                 num_layers=3):
        """
        Generates one query per BEV cell with an MLP over analytic features of the cell
        centre (x, y) in metres: [x, y, x^2, y^2, atan2(x, y)], batch-normalised.

        Args:
            bev_size: Resolution (H, W) of the BEV grid.
            bev_fov: ((x_min, x_max), (y_min, y_max)) in metres. Must be square: the x extent
                is applied to both axes.
            embed_dim: The dimension of the query embedding.
            hidden_dim: Hidden dimension of the MLP.
            num_layers: Number of MLP layers.
        """
        super().__init__()
        self.bev_h, self.bev_w = bev_size
        self.bev_fov = bev_fov
        # Non-persistent: the grid is derived from the configuration, not learned, so it stays
        # out of the state_dict and a checkpoint can be reloaded at another grid.
        self.register_buffer('local_grid_homo', make_local_bev_grid(self.bev_h, self.bev_w, bev_fov[0][1] - bev_fov[0][0]), persistent=False)

        in_dim = 5
        self.input_bn = nn.BatchNorm1d(in_dim)

        layers = []
        running = in_dim
        for i in range(num_layers - 1):
            layers.append(nn.Linear(running, hidden_dim))
            layers.append(nn.GELU())
            running = hidden_dim
        layers.append(nn.Linear(running, embed_dim))

        self.mlp = nn.Sequential(*layers)

        # Initialize weights
        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, current_ego_pose):
        """
        Args:
            current_ego_pose: (Batch, 4, 4)
                The transformation from Ego-Frame to the Fixed Global-Frame (at t=0).
        Returns:
            bev_queries: (Batch, H*W, embed_dim)
        """
        B = current_ego_pose.shape[0]

        local_grid = self.local_grid_homo.unsqueeze(0).expand(B, -1, -1, -1)  # (B, H, W, 4)
        flat_grid = local_grid.view(B, -1, 4)  # Reshape to (B, N, 4) where N = H*W
        global_coords = torch.bmm(current_ego_pose, flat_grid.transpose(1, 2))
        global_points = global_coords.transpose(1, 2)[..., :2]  # (B, H*W, 2)

        pos_x = global_points[..., 0:1]
        pos_y = global_points[..., 1:2]
        # atan2 takes (x, y) in this order: the angle is measured from the +y axis.
        mlp_input = torch.cat([pos_x, pos_y, pos_x ** 2, pos_y ** 2, torch.atan2(pos_x, pos_y)], dim=-1)
        # BatchNorm1d expects (N, C, L); features must be in dim=1.
        mlp_input = self.input_bn(mlp_input.transpose(1, 2)).transpose(1, 2)

        return self.mlp(mlp_input)  # (B, H*W, embed_dim)


class Attention(nn.Module):
    """Single cross-attention layer with separate pre-norms on query, key and value."""
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm_q = nn.LayerNorm(dim)
        self.norm_k = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)

        self.proj_out = nn.Linear(dim, dim, bias=True)

    def forward(self, query, key, value):
        query = self.norm_q(query)
        key = self.norm_k(key)
        value = self.norm_v(value)

        q = rearrange(self.to_q(query), 'b n (h d) -> b h n d', h=self.num_heads)
        k = rearrange(self.to_k(key), 'b n (h d) -> b h n d', h=self.num_heads)
        v = rearrange(self.to_v(value), 'b n (h d) -> b h n d', h=self.num_heads)
        out = F.scaled_dot_product_attention(
            query=q, key=k, value=v,
            attn_mask=None, dropout_p=0.0, is_causal=False,
            scale=self.scale,
        )
        return self.proj_out(rearrange(out, 'b h n d -> b n (h d)'))


class MLP(nn.Module):
    def __init__(self, in_features, mlp_ratio):
        super().__init__()
        hidden_features = mlp_ratio * in_features
        self.norm = nn.LayerNorm(in_features)
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)

    def forward(self, x):
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x
