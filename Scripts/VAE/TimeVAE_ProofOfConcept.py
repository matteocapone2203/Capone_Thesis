"""
TimeVAE (Desai, Narwariya, Malhotra, Vig — AAAI/arXiv 2021) for synthetic
fault-telemetry generation.

TimeVAE keeps a standard Conv1D VAE encoder but replaces the plain
deconvolutional decoder with an interpretable decoder that reconstructs the
window as a sum of explicit components:
  - a polynomial Trend component,
  - one or more Seasonal components (repeating patterns),
  - a per-window Level (bias) term.
Because the decoder is additive over these named components, each generated
window's trend/seasonal breakdown can be inspected and plotted separately,
which is especially informative for fault classes such as "Drifting" and
"Bias" where the trend component alone should dominate. A "base" (generic
deconvolutional) decoder is also available via --decoder base for a direct
comparison against a standard convolutional VAE.

The script loads real fault-telemetry windows for a chosen dataset/fault
class, trains the encoder/decoder pair with the VAE objective, then decodes
sampled latent vectors into synthetic windows. It saves a real-vs-synthetic
comparison plot, an interpretable component-decomposition plot (when using
the interpretable decoder), a JSON file of standardized evaluation metrics,
and the trained model weights, all under the resolved output directory. Run
`python TimeVAE_ProofOfConcept.py --help` for the full list of command-line
options.
"""
import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, os.path.abspath(os.path.join(_SCRIPT_DIR, os.pardir, "Utils")))
import common_utils as cu

plt.rcParams.update({
    'font.size': 14, 'axes.labelsize': 16, 'axes.titlesize': 18,
    'axes.linewidth': 2, 'lines.linewidth': 2
})


# Encoder (shared by both decoder variants)
class ConvEncoder(nn.Module):
    """Strided-Conv1d encoder mapping a window to the parameters (mean, log-variance) of its approximate posterior latent distribution."""
    def __init__(self, seq_length, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Flatten(),
        )
        # Run a dummy forward pass to infer the flattened feature size,
        # since it depends on seq_length.
        with torch.no_grad():
            self._flat_size = self.net(torch.zeros(1, 1, seq_length)).shape[1]
        self.fc_mu = nn.Linear(self._flat_size, latent_dim)
        self.fc_logvar = nn.Linear(self._flat_size, latent_dim)

    def forward(self, x):
        # Input windows of shape (batch, seq_length) get a channel axis for Conv1d.
        h = self.net(x.unsqueeze(1))
        return self.fc_mu(h), self.fc_logvar(h)


# Base decoder: generic deconvolutional (black-box) reconstruction, used as
# a non-interpretable baseline.
class BaseDecoder(nn.Module):
    """Deconvolutional decoder mapping a latent vector directly to a reconstructed window, with no interpretable internal structure."""
    def __init__(self, seq_length, latent_dim, flat_size):
        super().__init__()
        self.seq_length = seq_length
        self.flat_size = flat_size
        self.fc = nn.Linear(latent_dim, flat_size)
        self.net = nn.Sequential(
            nn.ConvTranspose1d(128, 64, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(64, 32, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 1, kernel_size=7, stride=2, padding=3, output_padding=1),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 128, self.flat_size // 128)
        out = self.net(h)
        # The transposed convolutions can overshoot the target length slightly, so the output is cropped.
        return out[:, 0, :self.seq_length]


# Interpretable decoder: Trend + Seasonality + Level
class TrendLayer(nn.Module):
    """Predicts the coefficients of a degree-`trend_poly` polynomial from the latent vector and evaluates it over the normalized time axis to produce the trend component."""
    def __init__(self, latent_dim, seq_length, trend_poly=2):
        super().__init__()
        self.trend_poly = trend_poly
        self.fc = nn.Linear(latent_dim, trend_poly + 1)
        # Powers of the normalized time axis, stored as a buffer so they follow
        # the module across devices without being trained.
        t = torch.linspace(0.0, 1.0, seq_length)
        powers = torch.stack([t ** p for p in range(trend_poly + 1)], dim=0)  # (P+1, seq_len)
        self.register_buffer("time_powers", powers)

    def forward(self, z):
        coeffs = self.fc(z)  # (batch, P+1) polynomial coefficients
        return coeffs @ self.time_powers  # (batch, seq_len) evaluated polynomial

class SeasonalLayer(nn.Module):
    """Predicts `num_seasons` values from the latent vector and tiles each value across `len_per_season` consecutive time steps to build a repeating seasonal pattern of length seq_length."""
    def __init__(self, latent_dim, seq_length, num_seasons):
        super().__init__()
        self.seq_length = seq_length
        self.num_seasons = max(1, num_seasons)
        self.len_per_season = max(1, seq_length // self.num_seasons)
        self.fc = nn.Linear(latent_dim, self.num_seasons)

    def forward(self, z):
        season_vals = self.fc(z)  # (batch, num_seasons)
        # Repeat each seasonal value len_per_season times to fill out the window.
        tiled = season_vals.repeat_interleave(self.len_per_season, dim=1)  # (batch, num_seasons*len_per_season)
        if tiled.shape[1] >= self.seq_length:
            tiled = tiled[:, :self.seq_length]
        else:
            # Pad the remainder (rounding artifact of seq_length / num_seasons)
            # by replicating the last value.
            pad = self.seq_length - tiled.shape[1]
            tiled = nn.functional.pad(tiled, (0, pad), mode='replicate')
        return tiled


class InterpretableDecoder(nn.Module):
    """Decoder that reconstructs a window as the sum of a Trend, a Seasonal, and a per-window Level (bias) component, so the contribution of each named component can be inspected separately."""
    def __init__(self, latent_dim, seq_length, trend_poly=2, num_seasons=10):
        super().__init__()
        self.trend = TrendLayer(latent_dim, seq_length, trend_poly)
        self.seasonal = SeasonalLayer(latent_dim, seq_length, num_seasons)
        self.level = nn.Linear(latent_dim, 1)

    def forward(self, z, return_components=False):
        trend = self.trend(z)
        seasonal = self.seasonal(z)
        level = self.level(z)  # (batch, 1) broadcasts over seq_len
        out = trend + seasonal + level
        if return_components:
            return out, {"trend": trend, "seasonal": seasonal, "level": level}
        return out


class TimeVAE(nn.Module):
    """Convolutional VAE combining the shared ConvEncoder with either the interpretable Trend+Seasonal+Level decoder or the generic BaseDecoder, selected via decoder_type."""
    def __init__(self, seq_length, latent_dim=16, decoder_type="interpretable",
                 trend_poly=2, num_seasons=10):
        super().__init__()
        self.seq_length = seq_length
        self.latent_dim = latent_dim
        self.decoder_type = decoder_type
        self.encoder = ConvEncoder(seq_length, latent_dim)
        if decoder_type == "base":
            self.decoder = BaseDecoder(seq_length, latent_dim, self.encoder._flat_size)
        elif decoder_type == "interpretable":
            self.decoder = InterpretableDecoder(latent_dim, seq_length, trend_poly, num_seasons)
        else:
            raise ValueError(f"Unknown decoder_type '{decoder_type}'. Expected 'base' or 'interpretable'.")

    def reparameterize(self, mu, logvar):
        """Draw a latent sample via the reparameterization trick so gradients can flow through the sampling step."""
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, x):
        # Encode, sample a latent vector with the reparameterization trick, decode.
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar

    def decode(self, z, return_components=False):
        """Map a latent vector to a reconstructed/generated window; if the interpretable decoder is active and return_components is set, also return the Trend/Seasonal/Level breakdown."""
        if self.decoder_type == "interpretable" and return_components:
            return self.decoder(z, return_components=True)
        return self.decoder(z)


def vae_loss(recon_x, x, mu, logvar, kl_weight=1.0):
    """VAE objective: summed reconstruction MSE plus the KL divergence between the approximate posterior and the standard normal prior, scaled by kl_weight (beta-VAE style)."""
    mse = nn.functional.mse_loss(recon_x, x, reduction='sum')
    # Closed-form KL divergence between N(mu, exp(logvar)) and N(0, 1).
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return mse + kl_weight * kld


def main():
    """Train the TimeVAE on one fault class, then generate synthetic windows from the prior, plot them (with the component breakdown for the interpretable decoder), evaluate and save metrics and weights."""
    # Build the shared CLI parser and add TimeVAE-specific options.
    parser = cu.build_arg_parser(default_epochs=5000, default_batch_size=32,
                                  default_fault_class="Drifting",
                                  description="TimeVAE fault-telemetry generator (Desai et al. 2021)")
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--decoder", type=str, default="interpretable", choices=["base", "interpretable"],
                         help="'interpretable' = Trend+Seasonality+Level (XAI-friendly); 'base' = generic deconvolutional decoder.")
    parser.add_argument("--trend-poly", type=int, default=2, help="Polynomial degree of the Trend component.")
    parser.add_argument("--num-seasons", type=int, default=10, help="Number of seasonal levels in the Seasonality component.")
    parser.add_argument("--kl-weight", type=float, default=1.0, help="Beta-VAE style weight on the KL term.")
    args = parser.parse_args()

    cu.set_seed(args.seed)
    device = cu.get_device(args.cpu)
    out_dir = cu.resolve_out_dir(args, __file__)
    print(f"Using device: {device}")

    # Load the real fault windows, augment them if the class is scarce, and
    # move the resulting tensor onto the training device.
    data = cu.load_fault_windows(args.dataset, args.fault_class, args.dataset_root)
    data = cu.augment_if_scarce(data, threshold=args.augment_threshold, seed=args.seed)
    num_samples, seq_length = data.shape
    tensor_data = cu.prepare_tensor_data(data, device)

    model = TimeVAE(seq_length=seq_length, latent_dim=args.latent_dim, decoder_type=args.decoder,
                     trend_poly=args.trend_poly, num_seasons=args.num_seasons).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    use_amp = cu.amp_enabled(device, args.amp)
    scaler = cu.make_grad_scaler(use_amp)
    print(f"Decoder: {args.decoder} | Mixed precision (AMP): {'ON' if use_amp else 'OFF'}")

    print(f"\nStarting TimeVAE Training on {num_samples} real '{args.fault_class}' windows...")
    # Epoch loop: each epoch shuffles the data and iterates over mini-batches,
    # accumulating the total loss as a GPU-resident tensor and converting to
    # a Python scalar only when printed, to avoid a per-batch blocking
    # synchronization.
    for epoch in range(args.epochs):
        indices = torch.randperm(num_samples)
        epoch_loss = torch.zeros((), device=device)

        for i in range(0, num_samples, args.batch_size):
            batch = cu.to_device(tensor_data[indices[i:i + args.batch_size]], device)

            optimizer.zero_grad(set_to_none=True)
            with cu.autocast_ctx(device, use_amp):
                recon_batch, mu, logvar = model(batch)
                loss = vae_loss(recon_batch, batch, mu, logvar, args.kl_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.detach()

        # Periodically report the average per-sample loss for the epoch;
        # this is the only point where .item() is called.
        if (epoch + 1) % 100 == 0 or epoch == 0:
            avg_loss = (epoch_loss / num_samples).item()
            print(f"Epoch [{epoch+1}/{args.epochs}], Loss: {avg_loss:.4f}")

    print("Training completed!\n")

    # Synthetic sample generation: decode random latent vectors. With the
    # interpretable decoder, also retrieve the per-component (Trend/Seasonal/
    # Level) breakdown for the interpretability plot below.
    model.eval()
    with torch.no_grad():
        z_random = torch.randn(args.n_synth, args.latent_dim, device=device)
        if args.decoder == "interpretable":
            synthetic_waves, components = model.decode(z_random, return_components=True)
            synthetic_waves = synthetic_waves.cpu().numpy()
        else:
            synthetic_waves = model.decode(z_random).cpu().numpy()
            components = None

    # Real-vs-synthetic comparison plot on the first few real windows.
    real_waves = data[:5]
    output_img = os.path.join(out_dir, f"TimeVAE_Results_{args.fault_class}.png")
    cu.plot_real_vs_synthetic(real_waves, synthetic_waves, args.fault_class, output_img)

    if components is not None:
        # Interpretability plot: decompose the first few synthetic windows
        # into their Trend / Seasonal / Level components, the core
        # explainability benefit of TimeVAE's interpretable decoder.
        n_show = min(3, args.n_synth)
        fig, axes = plt.subplots(n_show, 1, figsize=(10, 3.2 * n_show), squeeze=False)
        trend = components["trend"].cpu().numpy()
        seasonal = components["seasonal"].cpu().numpy()
        level = components["level"].cpu().numpy()
        for i in range(n_show):
            ax = axes[i, 0]
            ax.plot(synthetic_waves[i], label="Full reconstruction", color="black", linewidth=2)
            ax.plot(trend[i], label="Trend", linestyle="--")
            ax.plot(seasonal[i], label="Seasonal", linestyle=":")
            ax.axhline(level[i, 0], label="Level", color="gray", linestyle="-.", linewidth=1)
            ax.set_title(f"Synthetic window #{i} — component decomposition")
            ax.legend(fontsize=9)
            ax.grid(True)
        plt.tight_layout()
        components_img = os.path.join(out_dir, f"TimeVAE_Components_{args.fault_class}.png")
        plt.savefig(components_img, dpi=150)
        plt.close(fig)
        print(f"Interpretable component breakdown saved to: {components_img}")

    # Compute standardized evaluation metrics and persist metrics and weights.
    results = cu.evaluate_synthetic_quality(data, synthetic_waves, label=f"TimeVAE ({args.decoder}) — {args.fault_class}", seed=args.seed)
    cu.save_metrics_json(results, os.path.join(out_dir, f"TimeVAE_Metrics_{args.fault_class}.json"))

    model_path = os.path.join(out_dir, f"TimeVAE_Model_{args.fault_class}.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Model weights saved to: {model_path}")


if __name__ == "__main__":
    # Convert expected setup/runtime errors into a clean error message and
    # non-zero exit code instead of a full traceback.
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[TimeVAE_ProofOfConcept] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
