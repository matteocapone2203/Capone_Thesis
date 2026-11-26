"""
1D U-Net DDPM (Residual blocks, a self-attention bottleneck, and an
exponential moving average of weights) for synthetic fault-telemetry
generation.

Compared to the plain convolutional denoiser, the U-Net architecture adds
an encoder/decoder structure with skip connections (to preserve
fine-grained local detail) and a self-attention block at the bottleneck (to
capture global trends such as Bias or Drifting that local convolutions
alone tend to miss). Training tracks an exponential moving average (EMA) of
the model weights, which is used for generation since EMA weights typically
produce smoother, more stable samples than the raw training weights. The
bottleneck attention block also stores its last attention map
(`self.last_attn_weights`), which can be used to inspect which parts of a
generated window the model attended to most.

The script loads real fault-telemetry windows for a chosen dataset/fault
class, trains the U-Net denoiser with the standard DDPM noise-prediction
objective, then generates synthetic windows by running the learned reverse
(denoising) process with the EMA weights. It saves a real-vs-synthetic
comparison plot, a JSON file of standardized evaluation metrics, the EMA
model weights, and a .mat file containing the raw synthetic windows, all
under the resolved output directory. Run
`python DiffusionUNet_ProofOfConcept.py --help` for the full list of
command-line options.
"""
import os
import sys
import math
import copy

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, os.path.abspath(os.path.join(_SCRIPT_DIR, os.pardir, "Utils")))
import common_utils as cu

plt.rcParams.update({
    'font.size': 14, 'axes.labelsize': 16, 'axes.titlesize': 18,
    'axes.linewidth': 2, 'lines.linewidth': 2
})


# 1D U-Net denoising model
class ResidualBlock1D(nn.Module):
    """Conv1d residual block with GroupNorm and additive time-step embedding injection; projects the input to out_ch via a 1x1 skip convolution when in_ch differs from out_ch."""
    def __init__(self, in_ch, out_ch, time_dim, kernel_size=9):
        """Two convolutions with group normalization and a time-embedding shift."""
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding)
        self.norm1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.act = nn.SiLU()
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        """Apply conv-norm-activation twice, adding the projected time embedding in between, and add the (projected) input as a residual."""
        h = self.act(self.norm1(self.conv1(x)))
        h = h + self.time_proj(t_emb).unsqueeze(2)
        h = self.act(self.norm2(self.conv2(h)))
        return h + self.skip(x)


class SinusoidalPositionEmbeddings(nn.Module):
    """Maps an integer diffusion time step to a fixed-size sinusoidal embedding, giving the network a continuous representation of the current noise level."""
    def __init__(self, dim):
        """Store the embedding dimension."""
        super().__init__()
        self.dim = dim

    def forward(self, time):
        """Return a (batch, dim) tensor of sine and cosine features at geometrically spaced frequencies."""
        device = time.device
        half_dim = self.dim // 2
        # Frequencies decay geometrically from 1 down to 1/10000.
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = time[:, None].float() * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class Attention1D(nn.Module):
    """
    Multi-head self-attention block applied over the sequence dimension at
    the U-Net bottleneck, used to capture global trends (such as Bias or
    Drifting) that local convolutions alone cannot see. The last computed
    attention map is cached in `last_attn_weights` for post-hoc inspection
    of which time steps the model attended to most.
    """
    def __init__(self, channels):
        """Multi-head self-attention with group normalization over the time axis."""
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=channels, num_heads=4, batch_first=True)
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.last_attn_weights = None  # (batch, seq_len, seq_len), averaged over heads

    def forward(self, x):
        """Apply pre-normalized self-attention along the time axis and add the result to the input (residual connection)."""
        b, c, l = x.shape
        x_norm = self.norm(x).permute(0, 2, 1)  # (batch, seq_len, channels)
        attn_out, attn_weights = self.mha(x_norm, x_norm, x_norm, need_weights=True, average_attn_weights=True)
        self.last_attn_weights = attn_weights.detach()
        return x + attn_out.permute(0, 2, 1)


class UNet1D(nn.Module):
    """
    1D U-Net noise predictor: a strided-Conv1d encoder progressively
    downsamples the input while doubling channel width at each stage
    (per ch_mults), an attention-augmented residual bottleneck processes
    the coarsest representation, and a transposed-Conv1d decoder upsamples
    back to the original resolution, concatenating each stage's encoder
    output as a skip connection to recover fine-grained detail.
    """
    def __init__(self, in_channels=1, base_ch=64, ch_mults=(1, 2, 4), time_dim=128):
        """Build the encoder, the attention bottleneck and the decoder with skip connections."""
        super().__init__()
        # Diffusion-step embedding: sinusoidal features refined by a small MLP.
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        prev_ch = in_channels
        encoder_channels = []
        for mult in ch_mults:
            ch = base_ch * mult
            self.encoders.append(nn.ModuleList([
                ResidualBlock1D(prev_ch, ch, time_dim),
                ResidualBlock1D(ch, ch, time_dim),
            ]))
            encoder_channels.append(ch)
            self.downsamples.append(nn.Conv1d(ch, ch, 4, stride=2, padding=1))
            prev_ch = ch

        self.bottleneck = nn.ModuleList([
            ResidualBlock1D(prev_ch, prev_ch, time_dim),
            Attention1D(prev_ch),
            ResidualBlock1D(prev_ch, prev_ch, time_dim),
        ])

        # Decoder stages mirror the encoder; each stage receives the matching
        # encoder output as an extra skip-connection input (ch + skip_ch channels).
        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i, mult in enumerate(reversed(ch_mults)):
            ch = base_ch * mult
            skip_ch = encoder_channels[len(ch_mults) - 1 - i]
            self.upsamples.append(nn.ConvTranspose1d(prev_ch, ch, 4, stride=2, padding=1))
            self.decoders.append(nn.ModuleList([
                ResidualBlock1D(ch + skip_ch, ch, time_dim),
                ResidualBlock1D(ch, ch, time_dim),
            ]))
            prev_ch = ch

        self.out_conv = nn.Sequential(
            nn.GroupNorm(min(8, prev_ch), prev_ch),
            nn.SiLU(),
            nn.Conv1d(prev_ch, in_channels, 1),
        )

    @property
    def attention_block(self):
        """The bottleneck self-attention module, exposed to read its cached attention map."""
        return self.bottleneck[1]

    def forward(self, x, t):
        """Predict the noise contained in `x` (batch, channels, length) at diffusion step `t` (batch,)."""
        t_emb = self.time_embed(t)

        # Pad the sequence length up to a multiple of 2**depth so it can be
        # downsampled and upsampled by exact factors of 2 at each stage,
        # then crop back to the original length at the end.
        depth = len(self.encoders)
        factor = 2 ** depth
        orig_len = x.shape[-1]
        pad_len = (factor - orig_len % factor) % factor
        if pad_len > 0:
            x = nn.functional.pad(x, (0, pad_len))

        # Encoder: apply two residual blocks per stage, store the result as
        # a skip connection, then downsample for the next stage.
        skips = []
        for (res1, res2), down in zip(self.encoders, self.downsamples):
            x = res1(x, t_emb)
            x = res2(x, t_emb)
            skips.append(x)
            x = down(x)

        # Bottleneck: residual block, self-attention, residual block.
        x = self.bottleneck[0](x, t_emb)
        x = self.bottleneck[1](x)
        x = self.bottleneck[2](x, t_emb)

        # Decoder: upsample, concatenate the matching encoder skip
        # connection (padding for any off-by-one length mismatch), then
        # apply two residual blocks per stage.
        for up, (res1, res2) in zip(self.upsamples, self.decoders):
            x = up(x)
            skip = skips.pop()
            if x.shape[-1] != skip.shape[-1]:
                x = nn.functional.pad(x, (0, skip.shape[-1] - x.shape[-1]))
            x = torch.cat([x, skip], dim=1)
            x = res1(x, t_emb)
            x = res2(x, t_emb)

        x = self.out_conv(x)
        if pad_len > 0:
            x = x[..., :orig_len]
        return x


class EMA:
    """
    Maintains an exponential moving average of the model's weights in a
    separate shadow copy, updated after every optimizer step. Generation
    uses the EMA shadow model rather than the raw training weights, since
    the averaged weights typically produce smoother, more stable samples.
    """
    def __init__(self, model, decay=0.995):
        """Keep an exponential moving average copy of the model weights."""
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        """Move every shadow parameter towards the corresponding parameter of `model` by a factor (1 - decay)."""
        for s_param, m_param in zip(self.shadow.parameters(), model.parameters()):
            s_param.data.mul_(self.decay).add_(m_param.data, alpha=1 - self.decay)

    def forward(self, *args, **kwargs):
        """Run the shadow model, so the EMA object can be called like the network itself."""
        return self.shadow(*args, **kwargs)


def main():
    """Train the unconditional U-Net on one fault class, then generate, evaluate and save synthetic windows."""
    # Build the shared CLI parser and add U-Net-diffusion-specific options.
    parser = cu.build_arg_parser(default_epochs=1000, default_batch_size=4,
                                  default_fault_class="Drifting",
                                  description="1D U-Net DDPM fault-telemetry generator")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--timesteps", type=int, default=500, help="Number of diffusion steps T.")
    parser.add_argument("--base-ch", type=int, default=64)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    args = parser.parse_args()

    cu.set_seed(args.seed)
    device = cu.get_device(args.cpu)
    out_dir = cu.resolve_out_dir(args, __file__)
    print(f"Using device: {device}")

    data = cu.load_fault_windows(args.dataset, args.fault_class, args.dataset_root)
    data = cu.augment_if_scarce(data, threshold=args.augment_threshold, seed=args.seed)
    num_samples, seq_length = data.shape
    n_channels = 1
    data_3d = data[:, np.newaxis, :]  # (num_samples, 1, seq_len)

    # Diffusion models work best centered around 0; kept CPU-resident by
    # default (ESA windows can be 10000 samples long) with automatic
    # per-batch transfer to GPU, and automatic full-residency if it fits.
    tensor_data = cu.prepare_tensor_data(data_3d, device, transform=lambda t: t * 2.0 - 1.0)

    # Precompute the fixed forward-process noise schedule: beta is the
    # per-step noise variance, alpha_bar is the cumulative product of
    # (1 - beta), used to directly sample x_t from x_0 at any step.
    T = args.timesteps
    beta = torch.linspace(0.0001, 0.02, T, device=device)
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)

    model = UNet1D(in_channels=n_channels, base_ch=args.base_ch, ch_mults=(1, 2, 4)).to(device)
    ema = EMA(model, decay=args.ema_decay)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * math.ceil(num_samples / args.batch_size)
    )

    use_amp = cu.amp_enabled(device, args.amp)
    scaler = cu.make_grad_scaler(use_amp)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print(f"Mixed precision (AMP): {'ON' if use_amp else 'OFF'}")

    print(f"\nStarting Diffusion U-Net Training on {num_samples} real '{args.fault_class}' windows...")
    print(f"Config: T={T} steps, U-Net 1D, EMA decay={args.ema_decay}\n")

    # Epoch loop: each epoch shuffles the data and iterates over mini-batches,
    # accumulating the total loss as a GPU-resident tensor and converting to
    # a Python scalar only when printed, to avoid a per-batch blocking
    # synchronization.
    for epoch in range(args.epochs):
        model.train()
        indices = torch.randperm(num_samples)
        epoch_loss = torch.zeros((), device=device)
        num_batches = 0

        for i in range(0, num_samples, args.batch_size):
            x_0 = cu.to_device(tensor_data[indices[i:i + args.batch_size]], device)
            b_size = x_0.size(0)

            # Sample a random diffusion step per example and the noise added
            # at that step, then build the noisy input x_t in closed form
            # (the standard DDPM forward-process shortcut).
            t = torch.randint(0, T, (b_size,), device=device)
            noise = torch.randn_like(x_0)
            a_bar_t = alpha_bar[t].view(-1, 1, 1)
            x_t = torch.sqrt(a_bar_t) * x_0 + torch.sqrt(1 - a_bar_t) * noise

            # Train the network to predict the noise that was added, with
            # gradient clipping for stability and a cosine LR schedule.
            optimizer.zero_grad(set_to_none=True)
            with cu.autocast_ctx(device, use_amp):
                predicted_noise = model(x_t, t)
                loss = nn.functional.mse_loss(predicted_noise, noise)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

            epoch_loss += loss.detach()
            num_batches += 1

        # Periodically report the average per-batch loss and current
        # learning rate for the epoch; this is the only point where
        # .item() is called.
        if (epoch + 1) % 100 == 0 or epoch == 0:
            avg_loss = (epoch_loss / max(num_batches, 1)).item()
            lr_now = optimizer.param_groups[0]['lr']
            print(f"Epoch [{epoch+1}/{args.epochs}] | Loss: {avg_loss:.6f} | LR: {lr_now:.2e}")

    print("\nDiffusion U-Net Training completed!\n")

    # Synthetic sample generation via the reverse diffusion process, using
    # the EMA shadow weights: start from pure Gaussian noise and iteratively
    # denoise from t=T-1 down to t=0.
    ema.shadow.eval()
    with torch.no_grad():
        x = torch.randn((args.n_synth, n_channels, seq_length), device=device)
        for t_step in reversed(range(T)):
            t_tensor = torch.full((args.n_synth,), t_step, dtype=torch.long, device=device)
            predicted_noise = ema.forward(x, t_tensor)

            alpha_t, alpha_bar_t, beta_t = alpha[t_step], alpha_bar[t_step], beta[t_step]
            mean = (1 / torch.sqrt(alpha_t)) * (x - (beta_t / torch.sqrt(1 - alpha_bar_t)) * predicted_noise)

            if t_step > 0:
                alpha_bar_prev = alpha_bar[t_step - 1]
                sigma = torch.sqrt(beta_t * (1 - alpha_bar_prev) / (1 - alpha_bar_t))
                x = mean + sigma * torch.randn_like(x)
            else:
                x = mean

        # Undo the [0,1] -> [-1,1] mapping applied to the training data.
        synthetic_waves_3d = ((x.cpu().numpy() + 1.0) / 2.0).clip(0, 1)  # (N, 1, seq_len)

    synthetic_waves = synthetic_waves_3d[:, 0, :]  # (N, seq_len) for the shared metrics suite
    real_plot = data[:5]
    synth_plot = synthetic_waves[:5]

    # Save a comparison plot, compute standardized evaluation metrics, and
    # persist model weights and the raw synthetic windows.
    output_img = os.path.join(out_dir, f"DiffusionUNet_Results_{args.fault_class}.png")
    cu.plot_real_vs_synthetic(real_plot, synth_plot, args.fault_class, output_img)

    results = cu.evaluate_synthetic_quality(data, synthetic_waves, label=f"DiffusionUNet — {args.fault_class}", seed=args.seed)
    cu.save_metrics_json(results, os.path.join(out_dir, f"DiffusionUNet_Metrics_{args.fault_class}.json"))

    model_path = os.path.join(out_dir, f"DiffusionUNet_{args.fault_class}.pth")
    torch.save(ema.shadow.state_dict(), model_path)
    print(f"Model saved to: {model_path}")

    mat_path = os.path.join(out_dir, f"Synthetic_{args.fault_class}.mat")
    time_vec = np.arange(seq_length)
    sio.savemat(mat_path, {'synthetic_data': synthetic_waves_3d, 'time': time_vec})
    print(f"Synthetic data saved to: {mat_path}")


if __name__ == "__main__":
    # Convert expected setup/runtime errors into a clean error message and
    # non-zero exit code instead of a full traceback.
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[DiffusionUNet_ProofOfConcept] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
