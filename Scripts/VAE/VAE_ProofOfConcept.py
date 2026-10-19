"""
Convolutional Variational Autoencoder (VAE) for synthetic fault-telemetry
generation.

The script loads real fault-telemetry windows for a chosen dataset/fault
class, trains a convolutional encoder/decoder pair with the standard VAE
objective (reconstruction error plus KL divergence to a standard normal
prior), then draws latent vectors from that prior and decodes them into
synthetic windows. It saves a four-panel figure (real windows, VAE
reconstructions, synthetic samples, and a real-vs-synthetic overlay), a JSON
file of standardized evaluation metrics, and the trained model weights, all
under the resolved output directory. Run
`python VAE_ProofOfConcept.py --help` for the full list of command-line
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


class ConvVAE(nn.Module):
    """Convolutional VAE: a strided-Conv1d encoder maps a window to a Gaussian latent distribution (mu, logvar), and a mirrored ConvTranspose1d decoder maps a sampled latent vector back to a window."""
    def __init__(self, seq_length=250, latent_dim=16):
        super().__init__()
        self.seq_length = seq_length
        self.latent_dim = latent_dim

        # Three stride-2 convolutions reduce the temporal length by a factor of 8.
        self.encoder = nn.Sequential(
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
            self._flat_size = self.encoder(torch.zeros(1, 1, seq_length)).shape[1]

        # Heads for the mean and log-variance of the approximate posterior.
        self.fc_mu = nn.Linear(self._flat_size, latent_dim)
        self.fc_logvar = nn.Linear(self._flat_size, latent_dim)

        # The decoder mirrors the encoder: a linear layer restores the
        # flattened feature map, three transposed convolutions upsample it.
        self.decoder_fc = nn.Linear(latent_dim, self._flat_size)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(128, 64, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(64, 32, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 1, kernel_size=7, stride=2, padding=3, output_padding=1),
        )

    def encode(self, x):
        """Map an input window to the parameters (mean, log-variance) of its approximate posterior latent distribution."""
        h = self.encoder(x.unsqueeze(1))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        """Draw a latent sample via the reparameterization trick so gradients can flow through the sampling step."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """Map a latent vector back to a reconstructed/generated window of length seq_length."""
        h = self.decoder_fc(z)
        h = h.view(-1, 128, self._flat_size // 128)
        out = self.decoder(h)
        # The transposed convolutions can overshoot the target length slightly, so the output is cropped.
        return out[:, 0, :self.seq_length]

    def forward(self, x):
        # Encode, sample a latent vector with the reparameterization trick, decode.
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon_x, x, mu, logvar):
    """Standard VAE objective: summed reconstruction MSE plus the KL divergence between the approximate posterior and the standard normal prior."""
    mse = nn.functional.mse_loss(recon_x, x, reduction='sum')
    # Closed-form KL divergence between N(mu, exp(logvar)) and N(0, 1).
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return mse + kld


def main():
    """Train the VAE on one fault class, then generate synthetic windows from the prior, plot, evaluate and save metrics and weights."""
    # Build the shared CLI parser and add VAE-specific options.
    parser = cu.build_arg_parser(default_epochs=5000, default_batch_size=32,
                                  default_fault_class="Spikes",
                                  description="Convolutional VAE fault-telemetry generator")
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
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

    model = ConvVAE(seq_length=seq_length, latent_dim=args.latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # float16 autocast was found to overflow in the very first forward pass on
    # a freshly initialized network for the majority of random seeds tested on
    # this GPU, producing an unrecoverable NaN loss from the first epoch
    # onward; mixed precision is disabled here rather than risking the same
    # failure mode over a multi-thousand-epoch run.
    use_amp = False
    scaler = cu.make_grad_scaler(use_amp)
    print(f"Mixed precision (AMP): {'ON' if use_amp else 'OFF (disabled: float16 overflow risk on fresh init)'}")

    print(f"\nStarting VAE Training on {num_samples} real '{args.fault_class}' windows...")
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
                loss = vae_loss(recon_batch, batch, mu, logvar)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss ({loss.item()}) at epoch {epoch + 1}, batch starting at "
                    f"sample {i}: training diverged. Stopping instead of continuing for the "
                    f"full schedule with an unrecoverable NaN model.")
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

    # Synthetic sample generation and reconstruction of a few real windows,
    # both done with the trained model in evaluation mode.
    model.eval()
    with torch.no_grad():
        # Synthetic windows come from latent vectors drawn from the standard normal prior.
        z_random = torch.randn(args.n_synth, args.latent_dim, device=device)
        synthetic_waves = model.decode(z_random).cpu().numpy()

        # Reconstructions of real windows, for a visual check of the autoencoding quality.
        real_sample = tensor_data[:5] if tensor_data.device == device else cu.to_device(tensor_data[:5], device)
        recon_sample, _, _ = model(real_sample)
        recon_waves = recon_sample.cpu().numpy()

    real_waves = data[:5]
    print(f"Generated {args.n_synth} synthetic '{args.fault_class}' windows")

    # Build a 2x2 summary figure: real windows, VAE reconstructions of those
    # same windows, freshly sampled synthetic windows, and an overlay
    # comparing real and synthetic windows directly.
    time_axis = np.arange(seq_length)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    ax = axes[0, 0]
    for i in range(min(5, len(real_waves))):
        ax.plot(time_axis, real_waves[i], alpha=0.8)
    ax.set_title(f"Real '{args.fault_class}' Windows")
    ax.set_xlabel("Time Step"); ax.set_ylabel("Normalized Value"); ax.grid(True)

    ax = axes[0, 1]
    for i in range(min(5, len(recon_waves))):
        ax.plot(time_axis, recon_waves[i], linestyle='--', alpha=0.8)
    ax.set_title("VAE Reconstructions"); ax.set_xlabel("Time Step"); ax.grid(True)

    ax = axes[1, 0]
    for i in range(min(5, args.n_synth)):
        ax.plot(time_axis, synthetic_waves[i], linestyle='--', alpha=0.8)
    ax.set_title(f"Synthetic '{args.fault_class}' (from random z)")
    ax.set_xlabel("Time Step"); ax.set_ylabel("Normalized Value"); ax.grid(True)

    ax = axes[1, 1]
    for i in range(min(3, len(real_waves))):
        ax.plot(time_axis, real_waves[i], color='blue', alpha=0.5, label='Real' if i == 0 else None)
    for i in range(min(3, args.n_synth)):
        ax.plot(time_axis, synthetic_waves[i], color='red', alpha=0.5, linestyle='--', label='Synthetic' if i == 0 else None)
    ax.set_title("Overlay: Real vs Synthetic"); ax.set_xlabel("Time Step"); ax.legend(); ax.grid(True)

    plt.suptitle(f"VAE Fault Generation — {args.fault_class} ({num_samples} training windows)", fontsize=20)
    plt.tight_layout()
    output_img = os.path.join(out_dir, f"VAE_Results_{args.fault_class}.png")
    plt.savefig(output_img, dpi=150)
    plt.close(fig)
    print(f"Results saved to: {output_img}")

    # Compute standardized evaluation metrics and persist metrics and weights.
    results = cu.evaluate_synthetic_quality(data, synthetic_waves, label=f"VAE — {args.fault_class}", seed=args.seed)
    cu.save_metrics_json(results, os.path.join(out_dir, f"VAE_Metrics_{args.fault_class}.json"))

    model_path = os.path.join(out_dir, f"VAE_Model_{args.fault_class}.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Model weights saved to: {model_path}")


if __name__ == "__main__":
    # Convert expected setup/runtime errors into a clean error message and
    # non-zero exit code instead of a full traceback.
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[VAE_ProofOfConcept] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
