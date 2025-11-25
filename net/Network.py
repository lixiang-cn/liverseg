import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba 

class MultiScaleConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid_channels = out_channels // 4

        self.branch1 = nn.Sequential(
            nn.Conv3d(in_channels, mid_channels, kernel_size=1),
            nn.BatchNorm3d(mid_channels),
            nn.ReLU(inplace=False),  
            nn.Conv3d(mid_channels, mid_channels, kernel_size=3, padding=1)
        )

        self.branch2 = nn.Sequential(
            nn.Conv3d(in_channels, mid_channels, kernel_size=1),
            nn.BatchNorm3d(mid_channels),
            nn.ReLU(inplace=False),  
            nn.Conv3d(mid_channels, mid_channels, kernel_size=3, padding=2, dilation=2)
        )

        self.branch3 = nn.Sequential(
            nn.AvgPool3d(kernel_size=3, stride=1, padding=1),
            nn.Conv3d(in_channels, mid_channels, kernel_size=1),
            nn.BatchNorm3d(mid_channels),
            nn.ReLU(inplace=False)  
        )

        self.fuse = nn.Sequential(
            nn.Conv3d(3 * mid_channels, out_channels, kernel_size=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=False) 
        )

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm3d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)

        out = torch.cat([b1, b2, b3], dim=1)
        out = self.fuse(out)
        out = out + identity
        out = F.relu(out, inplace=False)

        return out

def build_3d_sincos_posemb(d, h, w, dim):
    c = dim // 6
    if c == 0:
        c = 1

    omega = 1.0 / (10000 ** (torch.arange(c).float() / c))

    z = torch.arange(d).float().unsqueeze(1) * omega.unsqueeze(0)  
    y = torch.arange(h).float().unsqueeze(1) * omega.unsqueeze(0) 
    x = torch.arange(w).float().unsqueeze(1) * omega.unsqueeze(0)

    pe_z = torch.cat([z.sin(), z.cos()], dim=1) 
    pe_y = torch.cat([y.sin(), y.cos()], dim=1) 
    pe_x = torch.cat([x.sin(), x.cos()], dim=1) 

    pe = (
        pe_z.unsqueeze(1).unsqueeze(1) +  
        pe_y.unsqueeze(0).unsqueeze(2) +  
        pe_x.unsqueeze(0).unsqueeze(0)    
    )

    total_dim = pe.size(-1)
    if total_dim < dim:
        pad = torch.zeros(d, h, w, dim - total_dim, device=pe.device)
        pe = torch.cat([pe, pad], dim=-1)
    elif total_dim > dim:
        pe = pe[..., :dim]

    return pe.view(1, -1, dim) 

class MambaProcessor3D(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = self.mamba(x)
        return x + residual


class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.beta = commitment_cost

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1 / self.num_embeddings, 1 / self.num_embeddings)

    def forward(self, z):
        z_flattened = z.permute(0, 2, 3, 4, 1).contiguous() 
        z_flattened = z_flattened.view(-1, self.embedding_dim)

        distances = (
                torch.sum(z_flattened ** 2, dim=1, keepdim=True)
                + torch.sum(self.embedding.weight ** 2, dim=1)
                - 2 * torch.matmul(z_flattened, self.embedding.weight.t())
        )

        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.size(0), self.num_embeddings, device=z.device)
        encodings.scatter_(1, encoding_indices, 1)

        quantized = torch.matmul(encodings, self.embedding.weight)
        quantized = quantized.view(z.shape).contiguous()

        e_latent_loss = F.mse_loss(quantized.detach(), z)
        q_latent_loss = F.mse_loss(quantized, z.detach())
        loss = q_latent_loss + self.beta * e_latent_loss

        quantized = z + (quantized - z).detach()

        return quantized, loss


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class Network(nn.Module):
    def __init__(self, in_channels=1, out_channels=3, features=[16, 32, 32, 64, 64]):
        super().__init__()
        self.encoder_blocks = nn.ModuleList()
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.decoder_blocks = nn.ModuleList()
        self.upsample_blocks = nn.ModuleList()

        prev_channels = in_channels
        for feature in features:
            self.encoder_blocks.append(MultiScaleConvBlock(prev_channels, feature))
            prev_channels = feature
            
        bottleneck_channels = features[-1]
        self.bottleneck = ConvBlock(features[-1], bottleneck_channels)
        prev_channels = bottleneck_channels 

        rev_features = features[::-1]
        for feature in rev_features:
            self.upsample_blocks.append(
                nn.ConvTranspose3d(prev_channels, feature, kernel_size=2, stride=2)
            )
            self.decoder_blocks.append(
                ConvBlock(in_channels=feature * 2, out_channels=feature)
            )
            prev_channels = feature

        self.final_conv = nn.Conv3d(prev_channels, out_channels, kernel_size=1)
        self.vq = VectorQuantizer(num_embeddings=features[-1], embedding_dim=1 * 8 * 8, commitment_cost=0.25)

        self.pos_embedding = nn.Parameter(
            build_3d_sincos_posemb(1, 8, 8, 64),
            requires_grad=False
        )
        self.mamba_processor = MambaProcessor3D(dim=64)

    def forward(self, x):
        skip_connections = []
        for enc in self.encoder_blocks:
            x = enc(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        x, vq_loss = self.vq(x)
        B, C, D, H, W = x.shape
        z_seq = x.view(B, C, -1).permute(0, 2, 1) 
        z_seq = z_seq + self.pos_embedding.to(x.device)
        z_seq = self.mamba_processor(z_seq) 
        x = z_seq.permute(0, 2, 1).view(B, C, D, H, W)
        skip_connections = skip_connections[::-1]

        for i in range(len(self.decoder_blocks)):
            x = self.upsample_blocks[i](x)
            skip = skip_connections[i]
            if x.shape != skip.shape:
                x = self._center_crop(x, skip.shape[2:])
            x = torch.cat((skip, x), dim=1)
            x = self.decoder_blocks[i](x)
        return self.final_conv(x), vq_loss

    def _center_crop(self, x, target_shape):
        _, _, d, h, w = x.shape
        td, th, tw = target_shape
        if d > td or h > th or w > tw:
            d1 = max((d - td) // 2, 0)
            h1 = max((h - th) // 2, 0)
            w1 = max((w - tw) // 2, 0)
            x = x[:, :, d1:d1 + td, h1:h1 + th, w1:w1 + tw]
        if d < td or h < th or w < tw:
            pd1 = max((td - d) // 2, 0)
            pd2 = max(td - d - pd1, 0)
            ph1 = max((th - h) // 2, 0)
            ph2 = max(th - h - ph1, 0)
            pw1 = max((tw - w) // 2, 0)
            pw2 = max(tw - w - pw1, 0)
            x = F.pad(x, (pw1, pw2, ph1, ph2, pd1, pd2), mode='constant', value=0)
        return x
