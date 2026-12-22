"""
OptimizedFMA_SR
=====================================================

Fourier-Modality Attention (FMA) network for RGB-guided thermal super-resolution.

Main components:
- FMA blocks: RFFT-domain fusion with learnable cutoffs and amplitude/phase gates
- Progressive 2x + 2x PixelShuffle upsampling with ICNR initialisation
- Optional post-processing: high-frequency modulation and texture-aware edge refinement
  (the edge residual bound max_residual is a learnable parameter mapped by a sigmoid
  into [0.05, max_max_residual])
- Optional channel attention and HR-space detail enhancement
- Stage-dependent bypass of the post-processing modules for three-stage training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# =====================================================================
#                         Helper functions
# =====================================================================

def icnr_init(tensor, scale=2):
    """
    ICNR initialisation: makes the convolution before PixelShuffle initially behave like
    nearest-neighbour upsampling, which removes checkerboard artefacts early in training.
    Works for any scale; tensor shape = (out_ch, in_ch, kH, kW) and out_ch must be
    divisible by scale^2.
    """
    out_ch, in_ch, kH, kW = tensor.shape
    sub_out = out_ch // (scale ** 2)
    subkernel = torch.empty(sub_out, in_ch, kH, kW)
    nn.init.kaiming_normal_(subkernel, a=0, mode='fan_in')
    kernel = subkernel.repeat_interleave(scale ** 2, dim=0)
    with torch.no_grad():
        tensor.copy_(kernel)


def sobel_filter(x):
    """Sobel gradient magnitude for a single-channel image, input [B,1,H,W]"""
    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    gx = F.conv2d(x, sobel_x, padding=1)
    gy = F.conv2d(x, sobel_y, padding=1)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)


def local_variance_map(x, kernel_size=7):
    """
    Local variance map (texture-density estimate).

    Input x: [B, 1, H, W], normalised to [0, 1]
    Output:  [B, 1, H, W], normalised to [0, 1]

    High local variance marks textured regions; low local variance marks flat regions
    (sky, road). The local variance is computed as E[X^2] - E[X]^2 with avg_pool2d.
    """
    pad = kernel_size // 2
    # E[X]
    mu = F.avg_pool2d(x, kernel_size, stride=1, padding=pad)
    # E[X^2]
    mu2 = F.avg_pool2d(x * x, kernel_size, stride=1, padding=pad)
    # Var = E[X^2] - E[X]^2 (numerical stability: clamp guards against negative float values)
    var = torch.clamp(mu2 - mu * mu, min=0.0)
    # Normalize to [0,1] (each image normalized independently)
    var_max = var.amax(dim=(-2, -1), keepdim=True) + 1e-8
    return var / var_max


# =====================================================================
#                         Optimized activation
# =====================================================================

class Hardsigmoid(nn.Module):
    def forward(self, x):
        return torch.clamp((x + 3) / 6, 0, 1)


class Softsign(nn.Module):
    def forward(self, x):
        return x / (1 + torch.abs(x))


def get_activation(name='silu'):
    if name == 'silu':
        return nn.SiLU() if hasattr(nn, 'SiLU') else nn.LeakyReLU(0.2, inplace=True)
    elif name == 'leaky_relu':
        return nn.LeakyReLU(0.2, inplace=True)
    else:
        return nn.SiLU() if hasattr(nn, 'SiLU') else nn.LeakyReLU(0.2, inplace=True)


# =====================================================================
#                    New: ChannelAttention
# =====================================================================

class ChannelAttention(nn.Module):
    """
    Lightweight channel attention (SE-Net style).

    Parameters: 2 * C * (C // reduction), i.e. very small.
    Lets the network select the channels most useful for texture reconstruction.
    Placed at the end of tail_before_shuffle, before PixelShuffle.
    """

    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(mid, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')

    def forward(self, x):
        # Joint average-pool + max-pool attention
        avg = self.fc(self.avg_pool(x))
        mx = self.fc(self.max_pool(x))
        attn = self.sigmoid(avg + mx)
        return x * attn


# =====================================================================
#              DetailEnhancement (deprecated; reflected in config files)
# =====================================================================

class DetailEnhancement(nn.Module):
    """
    Lightweight HR-space detail enhancement.

    Placed after PixelShuffle and before HF enhancement.

    Purpose:
    1. Uses the HR RGB image to compensate local high-frequency detail lost by PixelShuffle
    2. Suppresses checkerboard artefacts
    3. Very few parameters (about 50K)

    Design:
    - Residual structure; by default output = input, so existing results are unchanged
    - The bypass mechanism keeps early training stable
    """

    def __init__(self, channels=32, activation='silu'):
        super().__init__()
        self.rgb_branch = nn.Sequential(
            nn.Conv2d(3, channels, 3, 1, 1),
            get_activation(activation),
            nn.Conv2d(channels, channels, 3, 1, 1),
            get_activation(activation),
        )
        self.thermal_branch = nn.Sequential(
            nn.Conv2d(1, channels, 3, 1, 1),
            get_activation(activation),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, 1, 1),
            get_activation(activation),
            nn.Conv2d(channels, 1, 3, 1, 1),
        )
        # Initialize the output layer near zero so early training is an identity mapping
        nn.init.normal_(self.fusion[-1].weight, 0, 0.01)
        nn.init.zeros_(self.fusion[-1].bias)
        self.register_buffer('bypass_ratio', torch.tensor(1.0))

    def set_bypass_ratio(self, ratio):
        self.bypass_ratio.fill_(ratio)

    def forward(self, thermal, rgb):
        rf = self.rgb_branch(rgb)
        tf = self.thermal_branch(thermal)
        residual = self.fusion(torch.cat([rf, tf], dim=1))
        # Softsign clipping prevents oversized residuals
        residual = residual / (1 + torch.abs(residual)) * 0.08
        bypass = self.bypass_ratio
        return (1 - bypass) * (thermal + residual) + bypass * thermal


# =====================================================================
#                         Basic blocks
# =====================================================================

def conv3x3(in_ch, out_ch):
    return nn.Conv2d(in_ch, out_ch, 3, 1, 1)


class OptimizedDenseBlock(nn.Module):
    def __init__(self, ch, gc=64, activation='silu'):
        super().__init__()
        self.conv1 = conv3x3(ch, gc)
        self.conv2 = conv3x3(ch + gc, gc)
        self.conv3 = conv3x3(ch + 2 * gc, gc)
        self.conv4 = conv3x3(ch + 3 * gc, gc)
        self.conv5 = conv3x3(ch + 4 * gc, ch)
        self.act = get_activation(activation)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x1 = self.act(self.conv1(x))
        x2 = self.act(self.conv2(torch.cat([x, x1], dim=1)))
        x3 = self.act(self.conv3(torch.cat([x, x1, x2], dim=1)))
        x4 = self.act(self.conv4(torch.cat([x, x1, x2, x3], dim=1)))
        x5 = self.conv5(torch.cat([x, x1, x2, x3, x4], dim=1))
        return x5 * 0.2 + x


class OptimizedRRDB(nn.Module):
    def __init__(self, ch, gc=64, activation='silu'):
        super().__init__()
        self.db1 = OptimizedDenseBlock(ch, gc, activation)
        self.db2 = OptimizedDenseBlock(ch, gc, activation)
        self.db3 = OptimizedDenseBlock(ch, gc, activation)

    def forward(self, x):
        return self.db3(self.db2(self.db1(x))) * 0.2 + x


# =====================================================================
#                    RFFT utilities
# =====================================================================

def create_rfft_frequency_mask(H, W, cutoff, steepness=20.0, device='cpu'):
    W_rfft = W // 2 + 1
    xx = torch.arange(W_rfft, device=device, dtype=torch.float32)
    yy = torch.arange(H, device=device, dtype=torch.float32)
    yy = torch.where(yy > H // 2, yy - H, yy)
    yy_grid, xx_grid = torch.meshgrid(yy, xx, indexing="ij")
    rr = torch.sqrt(yy_grid ** 2 + xx_grid ** 2)
    rr_norm = rr / (max(H, W) // 2 + 1e-6)          # (H, W_rfft)
    # Per-channel cutoff support: cutoff may be a scalar or a (1, C, 1, 1) tensor
    if cutoff.dim() == 0:
        # Scalar cutoff (original behavior)
        mask_hf = torch.sigmoid(steepness * (rr_norm - cutoff))
        return mask_hf[None, None, :, :]
    else:
        # Per-channel cutoff: (1, C, 1, 1) -> (1, C, H, W_rfft)
        rr_norm = rr_norm[None, None, :, :]           # (1, 1, H, W_rfft)
        mask_hf = torch.sigmoid(steepness * (rr_norm - cutoff))  # broadcast -> (1, C, H, W_rfft)
        return mask_hf


# =====================================================================
#       Image-level high-frequency enhancement
# =====================================================================

class EasyTrainHFEnhancement(nn.Module):
    def __init__(self, cutoff_ratio=0.3, init_alpha=0.15,
                 max_alpha=0.4, learnable=True):
        super().__init__()
        if learnable:
            init_raw = math.log(init_alpha / (max_alpha - init_alpha + 1e-6))
            self.cutoff_raw = nn.Parameter(torch.tensor(0.0))
            self.alpha_raw = nn.Parameter(torch.tensor(init_raw))
        else:
            self.register_buffer('cutoff_raw', torch.tensor(0.0))
            self.register_buffer('alpha_raw', torch.tensor(0.0))
        self.max_alpha = max_alpha
        self.init_alpha = init_alpha
        self.register_buffer('bypass_ratio', torch.tensor(0.0))

    def set_bypass_ratio(self, ratio):
        self.bypass_ratio.fill_(ratio)

    def get_cutoff(self):
        return 0.15 + 0.35 * torch.sigmoid(self.cutoff_raw)

    def get_alpha(self):
        return 0.05 + (self.max_alpha - 0.05) * torch.sigmoid(self.alpha_raw)

    def forward(self, thermal, rgb):
        B, _, H, W = thermal.shape
        device = thermal.device
        rgb_gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        Xt = torch.fft.rfft2(thermal, norm="ortho")
        Xr = torch.fft.rfft2(rgb_gray, norm="ortho")
        Mt = torch.abs(Xt)
        Mr = torch.abs(Xr)
        Phit = torch.angle(Xt)
        Mr_mean = Mr.mean(dim=(-2, -1), keepdim=True) + 1e-8
        Mr_norm = Mr / Mr_mean
        cutoff = self.get_cutoff()
        alpha = self.get_alpha()
        mask_hf = create_rfft_frequency_mask(H, W, cutoff, steepness=5, device=device)
        enhancement = 1.0 + alpha * mask_hf * (Mr_norm - 1.0)
        enhancement = torch.clamp(enhancement, 0.5, 2.0)
        Mf = Mt * enhancement
        Xf = Mf * torch.exp(1j * Phit)
        enhanced = torch.fft.irfft2(Xf, s=(H, W), norm="ortho")
        bypass = self.bypass_ratio
        return (1 - bypass) * enhanced + bypass * thermal


# =====================================================================
#    Improved EasyTrainEdgeRefinement: adds a texture-aware mask
# =====================================================================

class EasyTrainEdgeRefinement(nn.Module):
    """
    Texture-aware edge refinement.

    1. local_variance_map estimates the local texture density of the RGB guide
    2. enhanced_mask = clamp(base_edge_mask + texture_weight * texture_map, 0, 1)
    3. texture_weight is learnable (initial value 0.3)

    The edge mask therefore covers both object contours and texture-dense regions
    (vegetation, clothing, building facades), so the edge-aware gradient loss acts on a
    larger region.
    """

    def __init__(self, channels=32, max_residual=0.12,
                 soft_zero_mean=True, activation='silu',
                 texture_kernel_size=7,
                 init_texture_weight=0.3,
                 learnable_texture_weight=True,
                 max_max_residual=0.30):   # hard cap for the learnable residual
        super().__init__()
        # max_residual is now a learnable parameter
        # sigmoid maps into [0.05, max_max_residual]; initial value = max_residual
        self.max_max_residual = max_max_residual
        _init_val = float(max_residual)
        _init_val = max(0.051, min(_init_val, max_max_residual - 0.001))
        _init_raw = math.log(
            (_init_val - 0.05) / (max_max_residual - _init_val + 1e-6))
        self.max_residual_raw = nn.Parameter(torch.tensor(_init_raw))
        # soft_zero_mean and softsign retained
        self.soft_zero_mean = soft_zero_mean
        self.softsign = Softsign()
        self.texture_kernel_size = texture_kernel_size

        # New: texture weight (learnable)
        if learnable_texture_weight:
            # sigmoid maps into [0.1, 0.6] to keep the weight from amplifying noise
            init_raw = math.log(
                (init_texture_weight - 0.1) / (0.5 - init_texture_weight + 1e-6))
            self.texture_weight_raw = nn.Parameter(torch.tensor(init_raw))
        else:
            self.register_buffer(
                'texture_weight_raw',
                torch.tensor(math.log(
                    (init_texture_weight - 0.1) / (0.5 - init_texture_weight + 1e-6))))
        self.learnable_texture_weight = learnable_texture_weight

        # Original modules
        self.edge_extract = nn.Sequential(
            nn.Conv2d(3, channels, 3, 1, 1),
            get_activation(activation),
            nn.Conv2d(channels, channels, 3, 1, 1),
            get_activation(activation),
        )
        self.thermal_feat = nn.Sequential(
            nn.Conv2d(1, channels, 3, 1, 1),
            get_activation(activation),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, 1, 1),
            get_activation(activation),
            nn.Conv2d(channels, 1, 3, 1, 1),
        )
        self._init_weights()
        self.register_buffer('bypass_ratio', torch.tensor(0.0))

        # CNN edge mask
        self.edge_mask_from_rgb = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1),
            get_activation(activation),
            nn.Conv2d(16, 1, 3, 1, 1),
            Hardsigmoid()
        )
        self.confidence_scale = 0.4

    def get_texture_weight(self):
        """Texture weight: sigmoid mapped into [0.1, 0.6]"""
        return 0.1 + 0.5 * torch.sigmoid(self.texture_weight_raw)

    def get_max_residual(self):
        """Learnable residual cap, sigmoid mapped into [0.05, max_max_residual]"""
        return 0.05 + (self.max_max_residual - 0.05) * torch.sigmoid(self.max_residual_raw)

    def set_bypass_ratio(self, ratio):
        self.bypass_ratio.fill_(ratio)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.fusion[-1].weight, 0, 0.02)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, thermal, rgb):
        # === Step 1: original CNN edge mask (RGB edge-location prior) ===
        base_edge_mask = self.edge_mask_from_rgb(rgb)  # [B,1,H,W]

        # === Step 2: thermal confidence ===
        thermal_grad = sobel_filter(thermal)
        thermal_grad_norm = (
                (thermal_grad - thermal_grad.min()) /
                (thermal_grad.max() - thermal_grad.min() + 1e-8)
        )
        confidence_map = thermal_grad_norm * self.confidence_scale

        # === Step 3: New: RGB texture density map ===
        rgb_gray = (0.299 * rgb[:, 0:1] +
                    0.587 * rgb[:, 1:2] +
                    0.114 * rgb[:, 2:3])  # [B,1,H,W]
        texture_map = local_variance_map(
            rgb_gray, kernel_size=self.texture_kernel_size)  # [B,1,H,W] in [0,1]

        # === Step 4: Fuse the three signals into the enhanced mask ===
        texture_weight = self.get_texture_weight()
        # base_edge_mask  provides edge locations
        # confidence_map  provides thermal edge confidence
        # texture_map     provides RGB texture-dense regions (new!)
        edge_mask = base_edge_mask * (1.0 + confidence_map) + \
                    texture_weight * texture_map
        edge_mask = torch.clamp(edge_mask, 0.0, 1.0)
        self.last_edge_mask = edge_mask.detach()

        # === Step 5: post-processing ===
        edge_feat = self.edge_extract(rgb)
        thermal_feat = self.thermal_feat(thermal)
        concat = torch.cat([edge_feat, thermal_feat], dim=1)
        raw_residual = self.fusion(concat)

        if self.soft_zero_mean:
            mean = raw_residual.mean(dim=(-2, -1), keepdim=True)
            residual = raw_residual - 0.8 * mean
        else:
            residual = raw_residual

        # soft clipping with the learnable max_residual
        max_res = self.get_max_residual()
        residual = self.softsign(residual / max_res) * max_res
        residual = residual * edge_mask

        bypass = self.bypass_ratio
        refined = thermal + residual
        return (1 - bypass) * refined + bypass * thermal


# =====================================================================
#                    Feature-level FMA block
# =====================================================================

class OptimizedPixelFMAGate(nn.Module):
    def __init__(self, channels, eps=1e-8,
                 beta_m=8.0, rho_m=0.05,
                 beta_p=8.0, rho_p=0.05,
                 learnable_threshold=True, learnable_beta=True,
                 use_phase_gate=True,   # ablation: False disables the phase gate (amplitude-only SE attention)
                 use_amplitude_gate=True,   # ablation: False disables the amplitude gate (HF gate only; LF unchanged)
                 init_cutoff_logit=0.0):   # Initial logit bias to force cutoff diversification across multiple FMA stages
        super().__init__()
        self.eps = eps
        self.last_energy = 0.0
        self.use_phase_gate = use_phase_gate   #
        self.use_amplitude_gate = use_amplitude_gate   # amplitude-gate ablation flag

        # New: cross-channel mixing after IRFFT, restoring channel interaction lost by per-channel frequency-domain ops
        self.post_fft_mix = nn.Sequential(
            nn.Conv2d(channels, channels, 1, 1, 0, bias=False),
            nn.SiLU(),
        )
        # NaN fix + signal protection: near-identity init keeps early FMA output unattenuated
        # Method: weight main diagonal = 1.0 (identity mapping), off-diagonal = small random perturbation
        # IRFFT output -> post_fft_mix -> nearly unchanged (SiLU(x) ~= x for x ~= 0), protecting the early FMA signal
        with torch.no_grad():
            self.post_fft_mix[0].weight.zero_()
            for c in range(channels):
                self.post_fft_mix[0].weight[c, c, 0, 0] = 1.0
            # Small perturbation keeps a gradient signal early in training (not perfectly identity)
            self.post_fft_mix[0].weight.add_(torch.randn_like(self.post_fft_mix[0].weight) * 0.01)

        # New: frequency-neighborhood interaction smooths out per-frequency gating discontinuities
        self.freq_interact = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        # Initialized as a unit kernel (identity); changes nothing at the start of training
        nn.init.zeros_(self.freq_interact.weight)
        self.freq_interact.weight.data[:, :, 1, 1] = 1.0

        if learnable_threshold:
            init_rho_m_raw = torch.logit(torch.tensor((float(rho_m) - 0.01) / 0.14))
            init_rho_p_raw = torch.logit(torch.tensor((float(rho_p) - 0.01) / 0.14))
            self.rho_m_raw = nn.Parameter(init_rho_m_raw)
            self.rho_p_raw = nn.Parameter(init_rho_p_raw)
        else:
            self.register_buffer('rho_m', torch.tensor(float(rho_m)))
            self.register_buffer('rho_p', torch.tensor(float(rho_p)))

        if learnable_beta:
            self.beta_m_raw = nn.Parameter(torch.tensor(0.5))
            self.beta_p_raw = nn.Parameter(torch.tensor(0.5))
        else:
            self.register_buffer('beta_m_raw', torch.tensor(0.5))
            self.register_buffer('beta_p_raw', torch.tensor(0.5))

        # Per-channel learnable cutoff: independent high/low-frequency split per channel
        # init_cutoff_logit forces initial diversification across multiple FMA stages (avoids all blocks starting identically)
        self.cutoff_raw = nn.Parameter(torch.full((1, channels, 1, 1), float(init_cutoff_logit)))

    def _safe_beta_m(self):
        return 4.0 + 12.0 * torch.sigmoid(self.beta_m_raw)   # [2,8] -> [4,16], sharper gating

    def _safe_beta_p(self):
        return 4.0 + 12.0 * torch.sigmoid(self.beta_p_raw)   # [2,8] -> [4,16]

    def _safe_rho_m(self):
        if hasattr(self, 'rho_m_raw'):
            return 0.01 + 0.14 * torch.sigmoid(self.rho_m_raw)
        return torch.clamp(self.rho_m, 0.01, 0.15)

    def _safe_rho_p(self):
        if hasattr(self, 'rho_p_raw'):
            return 0.01 + 0.14 * torch.sigmoid(self.rho_p_raw)
        return torch.clamp(self.rho_p, 0.01, 0.15)

    def _safe_cutoff(self):
        return 0.15 + 0.45 * torch.sigmoid(self.cutoff_raw)

    def _soft_gate(self, x, beta, rho):
        z = beta * (x - rho)
        return (z / (1 + torch.abs(z)) + 1) / 2

    def forward(self, xr, xt):
        with torch.amp.autocast('cuda', enabled=False):
            xr, xt = xr.float(), xt.float()
            # NaN fix: stronger detection, inf counts as anomalous too
            if torch.isnan(xr).any() or torch.isnan(xt).any() or \
               torch.isinf(xr).any() or torch.isinf(xt).any():
                self.last_energy = 0.0
                return xt
            # NaN fix: clamp keeps the original +/-7 (not over-tightened, to preserve feature information)
            xr = torch.clamp(xr, -7.0, 7.0)
            xt = torch.clamp(xt, -7.0, 7.0)
            B, C, H, W = xr.shape
            Xr = torch.fft.rfft2(xr, norm="ortho")
            Xt = torch.fft.rfft2(xt, norm="ortho")
            # NaN fix: detect NaN/Inf in FFT output (extreme inputs can produce them)
            # PyTorch nan_to_num does not support backprop through complex tensors; handle real and imaginary parts separately
            Xr = torch.complex(
                torch.nan_to_num(Xr.real, nan=0.0, posinf=0.0, neginf=0.0),
                torch.nan_to_num(Xr.imag, nan=0.0, posinf=0.0, neginf=0.0)
            )
            Xt = torch.complex(
                torch.nan_to_num(Xt.real, nan=0.0, posinf=0.0, neginf=0.0),
                torch.nan_to_num(Xt.imag, nan=0.0, posinf=0.0, neginf=0.0)
            )
            # Core NaN fix: torch.angle(0+0j) and torch.abs(0+0j) produce NaN gradients in backprop
            # Add a tiny imaginary bias to the complex tensor to avoid an exact 0+0j
            # Numerically inert (1e-8 is far below FFT precision) but removes the gradient singularity
            eps_complex = torch.complex(
                torch.zeros_like(Xr.real),
                torch.full_like(Xr.imag, 1e-8)
            )
            Xr_safe = Xr + eps_complex
            Xt_safe = Xt + eps_complex
            Mr, Mt = torch.abs(Xr_safe), torch.abs(Xt_safe)
            Phir, Phit = torch.angle(Xr_safe), torch.angle(Xt_safe)
            dM = torch.abs(Mr - Mt)
            dM_max = dM.amax(dim=(-2, -1), keepdim=True)
            # NaN fix: stronger division guard (min raised from 0.05 to 1e-4 for smoother gradients)
            #   The old min=0.05 made dM_norm jump under extreme values; the new value smooths gradients
            dM_norm = dM / torch.clamp(dM_max + 1e-6, min=0.05)
            dM_norm = torch.clamp(dM_norm, 0.0, 10.0)  # Upper bound prevents sigmoid saturation
            dphi = torch.atan2(
                torch.sin(Phir - Phit),
                torch.cos(Phir - Phit)) / math.pi
            beta_m, beta_p = self._safe_beta_m(), self._safe_beta_p()
            rho_m, rho_p = self._safe_rho_m(), self._safe_rho_p()
            # ablation: with use_amplitude_gate=False the amplitude gate is constant 1 (affects only the HF gate
            # w_rgb_hf; the LF weight w_th_lf still uses dM_norm, symmetric to the phase-gate ablation)
            if self.use_amplitude_gate:
                M_H = self._soft_gate(dM_norm, beta_m, rho_m)
            else:
                M_H = torch.ones_like(dM_norm)
            # ablation: with use_phase_gate=False the phase gate is constant 1 (pure amplitude SE attention)
            if self.use_phase_gate:
                P = self._soft_gate(1.0 - torch.abs(dphi), beta_p, rho_p)
            else:
                P = torch.ones_like(M_H)
            cutoff = self._safe_cutoff()
            mask_hf = create_rfft_frequency_mask(H, W, cutoff, steepness=5, device=xr.device)
            mask_lf = 1.0 - mask_hf
            w_rgb_hf = torch.clamp(0.01 + 0.98 * (P * M_H), 0.01, 0.99)  # Relaxed: [0.05,0.95] -> [0.01,0.99]
            w_rgb_hf = self.freq_interact(w_rgb_hf)  # Frequency-neighborhood smoothing
            w_rgb_hf = torch.clamp(w_rgb_hf, 0.01, 0.99)  # Re-clamp after smoothing
            X_hf = w_rgb_hf * Xr + (1 - w_rgb_hf) * Xt
            w_th_lf = torch.clamp(0.01 + 0.98 * (1.0 - dM_norm), 0.01, 0.999)  # Relaxed
            X_lf = (1 - w_th_lf) * Xr + w_th_lf * Xt
            Xf = mask_hf * X_hf + mask_lf * X_lf
            self.last_energy = float((w_rgb_hf * mask_hf).mean().detach().cpu())
            yf = torch.fft.irfft2(Xf, s=(H, W), norm="ortho")
            # NaN fix: detect NaN/Inf after IRFFT
            yf = torch.nan_to_num(yf, nan=0.0, posinf=0.0, neginf=0.0)
            yf = self.post_fft_mix(yf)   # Cross-channel mixing
        return torch.clamp(yf, -5.0, 5.0).to(xr.dtype)


class SpatialFusion(nn.Module):
    def __init__(self, channels, activation='silu'):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, 1, 0),
            get_activation(activation),
            nn.Conv2d(channels, channels, 1, 1, 0),
            Hardsigmoid()
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, rgb_feat, thermal_feat):
        concat = torch.cat([rgb_feat, thermal_feat], dim=1)
        attn = self.attn(concat)
        return attn * rgb_feat + (1 - attn) * thermal_feat


# =====================================================================
#                      Backbone network
# =====================================================================

class OptimizedFMA_SR(nn.Module):
    """
    FMA-SR network. All arguments except eps are keyword-only and required; the values used
    in the paper are in configs/ (CONFIG["model"]), and src/fma/build_model.py builds the
    network from them. Selected arguments:
    - num_fma_stages: 0 = spatial fusion, 1-3 = number of stacked FMA blocks
    - use_phase_gate / use_amplitude_gate: high-frequency gates of the FMA blocks (ablations)
    - use_hf_enhancement / use_edge_refinement: the two post-processing modules
    - use_detail_enhancement: HR-space DetailEnhancement module (off in all paper models)
    - texture_kernel_size, init_texture_weight, learnable_texture_weight: texture-aware
      edge refinement
    """

    def __init__(self,
                 *,
                 scale,
                 feat_ch,
                 num_rrdb_guidance,
                 num_fma_stages,
                 beta_m, rho_m,
                 beta_p, rho_p,
                 learnable_threshold,
                 learnable_beta,
                 debug,
                 activation,
                 use_hf_enhancement,
                 use_edge_refinement,
                 init_hf_alpha,
                 max_hf_alpha,
                 max_edge_residual,
                 max_max_edge_residual,   # hard cap on the edge residual
                 # texture-aware edge refinement parameters
                 use_detail_enhancement,
                 texture_kernel_size,
                 init_texture_weight,
                 learnable_texture_weight,
                 # gate ablations
                 use_phase_gate,
                 use_amplitude_gate,
                 eps=1e-8,
                 ):
        super().__init__()
        assert scale in [2, 4, 8,16]
        assert num_fma_stages in [0, 1, 2, 3]

        self.scale = scale
        self.debug = debug
        self.feat_ch = feat_ch
        self.num_fma_stages = num_fma_stages
        self.use_hf_enhancement = use_hf_enhancement
        self.use_edge_refinement = use_edge_refinement
        self.use_detail_enhancement = use_detail_enhancement
        self.activation = activation

        self.ir_encoder_head = nn.Conv2d(1, feat_ch, 3, 1, 1)
        # NaN fix: original kaiming fan_in gives std=0.471 for the 1->96 conv (abnormally large)
        # Switched to kaiming fan_out (std=0.048): keeps signal strength while removing the NaN risk
        # Note: normal_(0, 0.02) was tested and caused a large ep1 PSNR drop (signal too weak)
        # fan_out is the fix validated in earlier discussions
        nn.init.kaiming_normal_(self.ir_encoder_head.weight, a=0, mode='fan_out')
        nn.init.zeros_(self.ir_encoder_head.bias)

        # 1x SlimRRDB, gc=24, ~463k parameters, internal residual scaling fixed at 0.2
        self.ir_encoder_backbone = nn.Sequential(
            OptimizedRRDB(feat_ch, gc=24, activation=activation)
        )

        # ----- RGB guidance branch -----
        self.guidance_head = nn.Conv2d(3, feat_ch, 3, 1, 1)
        nn.init.kaiming_normal_(self.guidance_head.weight, a=0, mode='fan_in')
        nn.init.zeros_(self.guidance_head.bias)
        self.guidance_backbone = nn.Sequential(
            *[OptimizedRRDB(feat_ch, gc=64, activation=activation)
              for _ in range(num_rrdb_guidance)]
        )

        # ----- Feature-level fusion -----
        if num_fma_stages > 0:
            # With multiple stages, force initial cutoff diversification so blocks do not converge to the same band
            # cutoff_raw is sigmoid-mapped into [0.15, 0.60]:
            #   logit=-1.2 -> sigmoid(-1.2)=0.23 -> cutoff~=0.25 (low-frequency dominant)
            #   logit= 0.0 -> sigmoid( 0.0)=0.50 -> cutoff~=0.38 (mid-frequency)
            #   logit=+1.2 -> sigmoid(+1.2)=0.77 -> cutoff~=0.50 (high-frequency dominant)
            if num_fma_stages == 1:
                init_logits = [0.0]
            elif num_fma_stages == 2:
                init_logits = [+0.8, -0.8]  # Block 0 biased high-frequency, block 1 biased low-frequency
            elif num_fma_stages == 3:
                init_logits = [+1.2, 0.0, -1.2]  # High / mid / low frequency split across three blocks
            else:
                init_logits = [0.0] * num_fma_stages

            self.fma_blocks = nn.ModuleList([
                OptimizedPixelFMAGate(
                    channels=feat_ch, eps=eps,
                    beta_m=beta_m, rho_m=rho_m,
                    beta_p=beta_p, rho_p=rho_p,
                    learnable_threshold=learnable_threshold,
                    learnable_beta=learnable_beta,
                    use_phase_gate=use_phase_gate,   # Pass the ablation flag through
                    use_amplitude_gate=use_amplitude_gate,   # gate ablation flag
                    init_cutoff_logit=init_logits[i],   # Different initial cutoff per block index
                ) for i in range(num_fma_stages)
            ])
            # New: SE channel attention between FMA blocks (cross-stage feature recalibration)
            if num_fma_stages > 1:
                self.inter_fma_se = ChannelAttention(feat_ch, reduction=8)
            else:
                self.inter_fma_se = None
            # New: per-channel residual scaling (replaces the fixed ir_inject scalar)
            self.ir_inject_channel = nn.Parameter(torch.full((1, feat_ch, 1, 1), -0.847))
        else:
            self.fma_blocks = nn.ModuleList()
            self.spatial_blocks = nn.ModuleList([
                SpatialFusion(feat_ch, activation=activation) for _ in range(1)
            ])

        # ----- Progressive upsampling (2x + 2x, replaces single-step 4x PixelShuffle) -----
        # Structure: LR features -> PS(2x) -> 32ch @ 2Hx2W -> residual refinement -> PS(2x) -> 1ch @ 4Hx4W
        # Key advantage: one feature refinement at intermediate resolution avoids single-step 4x PS checkerboards
        if scale == 4:
            # Stage 1: feat_ch -> 32ch @ 2Hx2W
            self.tail_stage1 = nn.Sequential(
                nn.Conv2d(feat_ch, feat_ch, 3, 1, 1),
                get_activation(activation),
                nn.Conv2d(feat_ch, 32 * 4, 3, 1, 1),   # 128ch -> PS(2) -> 32ch
            )
            self.ps1 = nn.PixelShuffle(2)

            # Intermediate refinement: 32ch @ 2Hx2W, residual structure
            self.tail_mid = nn.Sequential(
                nn.Conv2d(32, 32, 3, 1, 1),
                get_activation(activation),
                nn.Conv2d(32, 32, 3, 1, 1),
                get_activation(activation),
            )

            # Stage 2: 32ch -> 1ch @ 4Hx4W
            self.tail_stage2 = nn.Conv2d(32, 1 * 4, 3, 1, 1)   # 4ch -> PS(2) -> 1ch
            self.ps2 = nn.PixelShuffle(2)

            # Initialization
            for m in [self.tail_stage1, self.tail_mid]:
                for layer in m.modules():
                    if isinstance(layer, nn.Conv2d):
                        nn.init.kaiming_normal_(layer.weight, a=0, mode='fan_in')
                        if layer.bias is not None:
                            nn.init.zeros_(layer.bias)
            nn.init.kaiming_normal_(self.tail_stage2.weight, a=0, mode='fan_in')
            nn.init.zeros_(self.tail_stage2.bias)
            # ICNR-initialize both pre-shuffle layers to remove early checkerboards
            icnr_init(self.tail_stage1[-1].weight, scale=2)
            icnr_init(self.tail_stage2.weight, scale=2)

        else:
            # scale=2/8 keeps the original single-step PS
            pre_shuffle_ch = scale * scale
            self.tail_before_shuffle = nn.Sequential(
                nn.Conv2d(feat_ch, 64, 3, 1, 1),
                get_activation(activation),
                nn.Conv2d(64, 32, 3, 1, 1),
                get_activation(activation),
                nn.Conv2d(32, 64, 3, 1, 1),
                get_activation(activation),
                ChannelAttention(64, reduction=8),
                nn.Conv2d(64, pre_shuffle_ch, 3, 1, 1),
            )
            for m in self.tail_before_shuffle.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            self.pixel_shuffle = nn.PixelShuffle(scale)

        # Learnable residual scaling, init ~=0.10, range [0.05, 0.50]
        self.res_scale_raw = nn.Parameter(torch.tensor(-2.197))
        # Learnable ir_feat injection weight, init ~=0.17, range [0.05, 0.35]
        # sigmoid(-0.847)*0.30 + 0.05 ~= 0.17, close to the old fixed value 0.2
        self.ir_inject_raw = nn.Parameter(torch.tensor(-0.847))

        # ----- New: HR-space detail enhancement -----
        if use_detail_enhancement:
            self.detail_enhance = DetailEnhancement(
                channels=32, activation=activation)

        # ----- High-frequency enhancement -----
        if use_hf_enhancement:
            self.hf_enhance = EasyTrainHFEnhancement(
                cutoff_ratio=0.3,
                init_alpha=init_hf_alpha,
                max_alpha=max_hf_alpha,
                learnable=True,
            )

        # ----- Improved edge refinement: texture-aware version -----
        if use_edge_refinement:
            self.edge_refine = EasyTrainEdgeRefinement(
                channels=32,
                max_residual=max_edge_residual,
                soft_zero_mean=True,
                activation=activation,
                texture_kernel_size=texture_kernel_size,
                init_texture_weight=init_texture_weight,
                learnable_texture_weight=learnable_texture_weight,
                max_max_residual=max_max_edge_residual,   # configurable hard cap
            )

        self.current_stage = 1

    def set_training_stage(self, stage):
        self.current_stage = stage
        if stage == 1:
            bypass = 0.5
        elif stage == 2:
            bypass = 0.1
        else:
            bypass = 0.0
        self.set_bypass_ratio(bypass)
        if self.debug:
            print(f"[FMA] Stage {stage}, bypass={bypass}")

    def set_bypass_ratio(self, ratio):
        if self.use_hf_enhancement:
            self.hf_enhance.set_bypass_ratio(ratio)
        if self.use_edge_refinement:
            self.edge_refine.set_bypass_ratio(ratio)

    def get_fma_stats(self):
        stats = []
        if self.num_fma_stages > 0:
            for idx, gate in enumerate(self.fma_blocks):
                stats.append({
                    "idx": idx, "type": "fma",
                    "rho_m": float(gate._safe_rho_m().detach().cpu()),
                    "rho_p": float(gate._safe_rho_p().detach().cpu()),
                    "beta_m": float(gate._safe_beta_m().detach().cpu()),
                    "beta_p": float(gate._safe_beta_p().detach().cpu()),
                    "cutoff": float(gate._safe_cutoff().detach().cpu().mean()),  # Per-channel mean
                    "energy": float(getattr(gate, 'last_energy', 0.0)),  # Fix: logger expects an energy field
                })
        if self.use_hf_enhancement:
            stats.append({
                "idx": "hf", "type": "hf_enhance",
                "cutoff": float(self.hf_enhance.get_cutoff().detach().cpu()),
                "alpha": float(self.hf_enhance.get_alpha().detach().cpu()),
                "bypass": float(self.hf_enhance.bypass_ratio.item()),
            })
        if self.use_edge_refinement:
            stats.append({
                "idx": "edge", "type": "edge_refine",
                "bypass": float(self.edge_refine.bypass_ratio.item()),
                "texture_weight": float(
                    self.edge_refine.get_texture_weight().detach().cpu()),
                "max_residual": float(          # monitoring of the learned residual cap
                    self.edge_refine.get_max_residual().detach().cpu()),
            })
        if self.use_detail_enhancement:
            stats.append({
                "idx": "detail", "type": "detail_enhance",
                "bypass": float(self.detail_enhance.bypass_ratio.item()),
            })
        return stats

    def get_fma_block_stats(self):
        stats = []
        if self.num_fma_stages > 0:
            for idx, gate in enumerate(self.fma_blocks):
                stats.append({
                    "idx": idx,
                    "rho_m": float(gate._safe_rho_m().detach().cpu()),
                    "rho_p": float(gate._safe_rho_p().detach().cpu()),
                    "beta_m": float(gate._safe_beta_m().detach().cpu()),
                    "beta_p": float(gate._safe_beta_p().detach().cpu()),
                    "cutoff": float(gate._safe_cutoff().detach().cpu().mean()),  # Per-channel mean
                })
        return stats

    def get_fma_energy(self):
        return [getattr(gate, 'last_energy', 0.0) for gate in self.fma_blocks]

    def forward(self, rgb, th_lr):
        if torch.isnan(rgb).any() or torch.isnan(th_lr).any():
            return F.interpolate(th_lr, scale_factor=self.scale,
                                 mode='bilinear', align_corners=False)
        rgb = torch.clamp(rgb, 0, 1)
        th_lr = torch.clamp(th_lr, 0, 1)
        self.last_rgb_input = rgb.detach()

        B, _, H_lr, W_lr = th_lr.shape
        H_hr, W_hr = H_lr * self.scale, W_lr * self.scale
        bicubic_hr = torch.clamp(
            F.interpolate(th_lr, scale_factor=self.scale,
                          mode='bicubic', align_corners=False), 0, 1)

        # ----- Feature extraction -----
        ir_feat = self.ir_encoder_backbone(self.ir_encoder_head(th_lr))
        rgb_lr = F.interpolate(rgb, size=(H_lr, W_lr), mode='area')
        rgb_feat = self.guidance_backbone(self.guidance_head(rgb_lr))

        # ----- Frequency-domain fusion -----
        if self.num_fma_stages > 0:
            y = ir_feat
            for i, fma in enumerate(self.fma_blocks):
                y = fma(rgb_feat, y)
                # SE channel attention between FMA blocks (inserted before the last block)
                if self.inter_fma_se is not None and i < len(self.fma_blocks) - 1:
                    y = self.inter_fma_se(y)
            # Per-channel residual scaling
            ir_inject_ch = 0.05 + 0.30 * torch.sigmoid(self.ir_inject_channel)
            y = y + ir_inject_ch * ir_feat
        else:
            ir_inject = 0.05 + 0.30 * torch.sigmoid(self.ir_inject_raw)
            y = ir_feat
            for block in self.spatial_blocks:
                y = block(rgb_feat, y)
            y = y + ir_inject * ir_feat

        # ----- Upsampling (progressive 2x+2x, global residual added onto bicubic) -----
        res_scale = 0.05 + 0.45 * torch.sigmoid(self.res_scale_raw)
        if self.scale == 4:
            x = self.ps1(self.tail_stage1(y))       # -> (B, 32, 2H, 2W)
            x = x + self.tail_mid(x)                # Intermediate residual refinement
            tail_residual = self.ps2(self.tail_stage2(x)) * res_scale
        else:
            tail_residual = self.pixel_shuffle(self.tail_before_shuffle(y)) * res_scale
        base_output = torch.clamp(bicubic_hr + tail_residual, 0, 1)

        output = base_output
        rgb_hr = rgb if rgb.shape[-2:] == (H_hr, W_hr) else \
            F.interpolate(rgb, size=(H_hr, W_hr),
                          mode='bilinear', align_corners=False)

        # ----- HR detail enhancement (new, before HF Enhancement) -----
        if self.use_detail_enhancement:
            output = torch.clamp(
                self.detail_enhance(output, rgb_hr), 0, 1)

        # ----- High-frequency enhancement -----
        if self.use_hf_enhancement:
            output = torch.clamp(self.hf_enhance(output, rgb_hr), 0, 1)

        # ----- Edge refinement (texture-aware version) -----
        if self.use_edge_refinement:
            output = self.edge_refine(output, rgb_hr)

        if torch.isnan(output).any() or torch.isinf(output).any():
            output = bicubic_hr

        # Expose edge_mask to the training loop
        if self.use_edge_refinement and hasattr(self, 'edge_refine'):
            self.last_edge_mask = self.edge_refine.last_edge_mask.detach()
        else:
            self.last_edge_mask = None

        return output


# =====================================================================
#                              Test
# =====================================================================

if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from configs.fma_refined import CONFIG

    print("\n" + "=" * 70)
    print("OptimizedFMA_SR self-test (FMA-Refined architecture)")
    print("=" * 70)

    model = OptimizedFMA_SR(scale=4, **CONFIG["model"])
    total = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total:,}")

    rgb = torch.rand(1, 3, 128, 128)
    th_lr = torch.rand(1, 1, 32, 32) * 0.4

    for stage in [1, 2, 3]:
        print(f"\n--- Stage {stage} ---")
        model.set_training_stage(stage)
        with torch.no_grad():
            out = model(rgb, th_lr)
        print(f"  output: {out.shape}, min={out.min():.3f}, max={out.max():.3f}")
        stats = model.get_fma_stats()
        for s in stats:
            if s['type'] == 'edge_refine':
                print(f"  edge_refine: bypass={s['bypass']:.2f}, "
                      f"texture_weight={s['texture_weight']:.3f}, "
                      f"max_residual={s['max_residual']:.4f}")
            elif s['type'] == 'detail_enhance':
                print(f"  detail_enhance: bypass={s['bypass']:.2f}")
    print("=" * 70)