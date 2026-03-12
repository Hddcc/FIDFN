from models.arch.blocks import *
import torch
from torch import nn, einsum
import numpy as np
import math
import torch.nn.functional as F
from einops import rearrange

# --- Base Attention Modules (GSA, RSA) ---
class GSA(nn.Module):
    def __init__(self, channels, num_heads=8, bias=False):
        super(GSA, self).__init__()    
        self.channels = channels
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(1, 1, 1))
        self.act = nn.ReLU()
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(channels * 3, channels * 3, kernel_size=3, stride=1, padding=1, groups=channels * 3, bias=bias)
        self.project_out = nn.Conv2d(channels, channels, kernel_size=1, bias=bias)

    def forward(self, x, prev_atns = None):
        b,c,h,w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = self.act(attn)
        out = (attn @ v)
        y = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        y = self.project_out(y)
        return y, attn

class RSA(nn.Module):
    def __init__(self, channels, num_heads, shifts=1, window_size=8, bias=False):
        super(RSA, self).__init__()    
        self.channels = channels
        self.shifts   = shifts
        self.window_size = window_size
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(1, 1, 1))
        self.act = nn.ReLU()
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(channels * 3, channels * 3, kernel_size=3, stride=1, padding=1, groups=channels * 3, bias=bias)
        self.project_out = nn.Conv2d(channels, channels, kernel_size=1, bias=bias)

    def forward(self, x, prev_atns = None):
        b,c,h,w = x.shape
        wsize = self.window_size
        x_ = x
        if self.shifts > 0 and wsize > 1:
            x_ = torch.roll(x_, shifts=(-wsize//2, -wsize//2), dims=(2,3))
        
        qkv = self.qkv_dwconv(self.qkv(x_))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) (h dh) (w dw) -> b head (h w) (dh dw) c', head=self.num_heads, dh=wsize, dw=wsize)
        k = rearrange(k, 'b (head c) (h dh) (w dw) -> b head (h w) (dh dw) c', head=self.num_heads, dh=wsize, dw=wsize)
        v = rearrange(v, 'b (head c) (h dh) (w dw) -> b head (h w) (dh dw) c', head=self.num_heads, dh=wsize, dw=wsize)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = self.act(attn)
        out = (attn @ v)
        out = rearrange(out, 'b head (h w) (dh dw) c -> b (head c) (h dh) (w dw)', head=self.num_heads, h=h//wsize, w=w//wsize, dh=wsize, dw=wsize)
        
        if self.shifts > 0 and wsize > 1:
            out = torch.roll(out, shifts=(wsize//2, wsize//2), dims=(2, 3))
        
        y = self.project_out(out)
        return y, attn

class GLT(nn.Module):
    def __init__(self, inp_channels, window_size, shifts, num_heads):
        super(GLT, self).__init__()
        self.inp_channels = inp_channels
        self.ffn = FeedForward(inp_channels, ffn_expansion_factor=2.66, bias=False)
        self.att = RSA(channels=inp_channels, num_heads=num_heads, shifts=shifts, window_size=window_size)
        self.att_g = GSA(channels=inp_channels, num_heads=num_heads)
        self.norm1 = LayerNorm(inp_channels, 'WithBias')
        self.norm2 = LayerNorm(inp_channels, 'WithBias')

    def forward(self, x):
        x = x + self.att(self.norm1(x))[0]
        x = x + self.att_g(self.norm1(x))[0]
        x = x + self.ffn(self.norm2(x))
        return x

class WIA_Attention(nn.Module):
    def __init__(self, ll_channels, hf_channels, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Conv2d(hf_channels, dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(ll_channels, dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(ll_channels, dim, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(dim, ll_channels, kernel_size=1, bias=False)

    def forward(self, ll_feat, hf_feat):
        b, c, h, w = ll_feat.shape
        
        query = self.q_proj(hf_feat)
        key = self.k_proj(ll_feat)
        value = self.v_proj(ll_feat)

        query = rearrange(query, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        key = rearrange(key, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        value = rearrange(value, 'b (head c) h w -> b head (h w) c', head=self.num_heads)

        attn_scores = torch.einsum('bhid,bhjd->bhij', query, key) * self.scale
        attn = F.softmax(attn_scores, dim=-1)

        out = torch.einsum('bhij,bhjd->bhid', attn, value)
        out = rearrange(out, 'b head (h w) c -> b (head c) h w', h=h, w=w)

        return self.out_proj(out)


class FIT(nn.Module):
    def __init__(self, ll_channels, hf_channels, num_heads):
        super().__init__()
        self.attention = WIA_Attention(ll_channels, hf_channels, ll_channels, num_heads)
        self.norm_ll = LayerNorm(ll_channels, 'WithBias')
        self.norm_hf = LayerNorm(hf_channels, 'WithBias')

        # The FFN will now process a combination of LL and HF features
        self.ffn_input_proj = nn.Conv2d(ll_channels + hf_channels, ll_channels, kernel_size=1, bias=False)
        self.ffn = FeedForward(ll_channels, ffn_expansion_factor=2.66, bias=False)
        self.norm_ffn = LayerNorm(ll_channels, 'WithBias')

    def forward(self, ll_feat, hf_feat):
        # 1. Attention where HF guides LL (same as before)
        attn_out = self.attention(self.norm_ll(ll_feat), self.norm_hf(hf_feat))
        ll_feat_attended = ll_feat + attn_out

        # 2. Fuse attended LL with original HF before the FFN
        ffn_input = torch.cat([ll_feat_attended, hf_feat], dim=1)
        ffn_input_projected = self.ffn_input_proj(ffn_input)

        # 3. Apply FFN to the fused and projected features
        ffn_out = self.ffn(self.norm_ffn(ffn_input_projected))

        # 4. Final residual connection
        final_out = ll_feat_attended + ffn_out
        return final_out

# --- Wavelet and U-Net Modules ---
class HaarWavelet(nn.Module):
    def __init__(self, in_channels):
        super(HaarWavelet, self).__init__()
        self.in_channels = in_channels
        haar_weights = torch.ones(4, 1, 2, 2)
        haar_weights[1, 0, 0, 1] = -1
        haar_weights[1, 0, 1, 1] = -1
        haar_weights[2, 0, 1, 0] = -1
        haar_weights[2, 0, 1, 1] = -1
        haar_weights[3, 0, 1, 0] = -1
        haar_weights[3, 0, 0, 1] = -1
        self.register_buffer('haar_weights', haar_weights.repeat(self.in_channels, 1, 1, 1))

    def forward(self, x, rev=False):
        if not rev:
            out = F.conv2d(x, self.haar_weights, bias=None, stride=2, groups=self.in_channels) / 4.0
            out = out.reshape(x.shape[0], self.in_channels, 4, x.shape[2] // 2, x.shape[3] // 2)
            out = torch.transpose(out, 1, 2)
            out = out.reshape(x.shape[0], self.in_channels * 4, x.shape[2] // 2, x.shape[3] // 2)
            return out
        else:
            out = x.reshape(x.shape[0], 4, self.in_channels, x.shape[2], x.shape[3])
            out = torch.transpose(out, 1, 2)
            out = out.reshape(x.shape[0], self.in_channels * 4, x.shape[2], x.shape[3])
            return F.conv_transpose2d(out, self.haar_weights, bias=None, stride=2, groups=self.in_channels)

class WFD(nn.Module):
    def __init__(self, dim_in, dim, need_conv=False):
        super(WFD, self).__init__()
        self.need_conv = need_conv
        self.dim = dim
        if self.need_conv:
            self.conv = nn.Conv2d(dim_in, self.dim, kernel_size=1, padding=0)
        self.dwt = HaarWavelet(self.dim)

    def forward(self, x):
        if self.need_conv:
            x = self.conv(x)
        
        dwt_out = self.dwt(x)
        ll = dwt_out.narrow(1, 0, self.dim)
        hf = dwt_out.narrow(1, self.dim, self.dim * 3)
        return ll, hf

# CORRECTED Upsampling-Fusion block for standard U-Net decoder
class UpBlock(nn.Module):
    def __init__(self, skip_ch, up_ch, out_ch):
        super(UpBlock, self).__init__()
        self.upsample = nn.ConvTranspose2d(up_ch, up_ch // 2, kernel_size=2, stride=2)
        self.conv = nn.Conv2d(skip_ch + up_ch // 2, out_ch, kernel_size=3, padding=1, bias=False)

    def forward(self, x_skip, x_up):
        x_up_sampled = self.upsample(x_up)
        fused = torch.cat([x_skip, x_up_sampled], dim=1)
        out = self.conv(fused)
        return out

# --- Main WFEN Architecture with WIA ---
class WFEN(nn.Module):
    def __init__(self, inchannel=3, min_ch=40, res_depth=6):
        super(WFEN, self).__init__()
        self.first_conv = nn.Conv2d(inchannel, min_ch, kernel_size=3, padding=1)

        # Encoder
        self.TransformerDown1 = nn.Sequential(
            GLT(inp_channels=min_ch, window_size=8, shifts=0, num_heads=4),
            GLT(inp_channels=min_ch, window_size=8, shifts=0, num_heads=4),
        )
        self.HaarDownsample1 = WFD(min_ch, min_ch, need_conv=False)
        
        self.TransformerDown2 = FIT(ll_channels=min_ch, hf_channels=min_ch * 3, num_heads=4)
        self.HaarDownsample2 = WFD(min_ch, min_ch * 2, need_conv=True)

        self.TransformerDown3 = FIT(ll_channels=min_ch * 2, hf_channels=min_ch * 6, num_heads=8)
        self.HaarDownsample3 = WFD(min_ch * 2, min_ch * 4, need_conv=True)

        # --- NEW: Downsampling Convs for Adjacent Cross-Scale Fusion ---
        # Downsample x1_feat (128x128, min_ch) to 64x64 (min_ch) for UpBlock2
        self.downsample_e1_to_e2_conv = nn.Conv2d(min_ch, min_ch, kernel_size=3, stride=2, padding=1)
        # Downsample x2_feat (64x64, min_ch) to 32x32 (min_ch) for UpBlock1
        self.downsample_e2_to_e3_conv = nn.Conv2d(min_ch, min_ch, kernel_size=3, stride=2, padding=1)

        # Bottleneck
        self.Transformer_bot = nn.Sequential(
            *[GLT(inp_channels=min_ch * 4, window_size=2, shifts=i % 2, num_heads=8) for i in range(res_depth)]
        )

        # Decoder (Corrected)
        self.UpBlock1 = UpBlock(skip_ch=min_ch*3, up_ch=min_ch*4, out_ch=min_ch*2)
        self.TransformerUp1 = GLT(inp_channels=min_ch * 2, window_size=4, shifts=0, num_heads=8)

        self.UpBlock2 = UpBlock(skip_ch=min_ch*2, up_ch=min_ch*2, out_ch=min_ch)
        self.TransformerUp2 = GLT(inp_channels=min_ch, window_size=8, shifts=1, num_heads=4)

        self.UpBlock3 = UpBlock(skip_ch=min_ch, up_ch=min_ch, out_ch=min_ch)
        self.TransformerUp3 = nn.Sequential(
            GLT(inp_channels=min_ch, window_size=8, shifts=0, num_heads=4),
            GLT(inp_channels=min_ch, window_size=8, shifts=0, num_heads=4),
        )

        self.out_conv = nn.Conv2d(min_ch, inchannel, kernel_size=3, padding=1)

    def forward(self, input_img):
        x_first = self.first_conv(input_img)

        # -- Encoder --
        x1 = self.TransformerDown1(x_first)
        x1_ll, x1_hf = self.HaarDownsample1(x1)

        x2_in = self.TransformerDown2(x1_ll, x1_hf)
        x2_ll, x2_hf = self.HaarDownsample2(x2_in)

        x3_in = self.TransformerDown3(x2_ll, x2_hf)
        x3_ll, _ = self.HaarDownsample3(x3_in)

        # -- Bottleneck --
        x_bot = self.Transformer_bot(x3_ll)

        # --- NEW: Adjacent Cross-Scale Fusion Decoder ---
        
        # Downsample E1 (x1) to E2's resolution (64x64)
        x1_feat_downsampled_to_e2 = self.downsample_e1_to_e2_conv(x1)

        # Downsample E2 (x2_in) to E3's resolution (32x32)
        x2_feat_downsampled_to_e3 = self.downsample_e2_to_e3_conv(x2_in)

        # Decoder Stage 1 (UpBlock1): Fuses E3 (x3_in) + x2_feat_downsampled_to_e3
        fused_skip_1 = torch.cat([x3_in, x2_feat_downsampled_to_e3], dim=1)
        x_up1 = self.UpBlock1(fused_skip_1, x_bot)
        x_up1 = self.TransformerUp1(x_up1)

        # Decoder Stage 2 (UpBlock2): Fuses E2 (x2_in) + x1_feat_downsampled_to_e2
        fused_skip_2 = torch.cat([x2_in, x1_feat_downsampled_to_e2], dim=1)
        x_up2 = self.UpBlock2(fused_skip_2, x_up1)
        x_up2 = self.TransformerUp2(x_up2)

        # Decoder Stage 3 (UpBlock3): Standard fusion with E1 (x1)
        x_up3 = self.UpBlock3(x1, x_up2)
        x_up3 = self.TransformerUp3(x_up3)

        out_img = self.out_conv(x_up3 + x_first)
        
        return out_img