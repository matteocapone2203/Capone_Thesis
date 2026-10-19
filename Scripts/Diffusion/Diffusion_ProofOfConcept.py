"""
Simple 1D DDPM (Denoising Diffusion Probabilistic Model) for synthetic
fault-telemetry generation.

This is a lightweight, non-U-Net denoising network: a small stack of plain
Conv1d layers with sinusoidal time-step embeddings injected additively at
each layer, trained to predict the noise added to a window at a randomly
sampled diffusion step. The script loads real fault-telemetry windows for a
chosen dataset/fault class, trains the denoising network on the standard
DDPM noise-prediction objective, then generates synthetic windows by running
the learned reverse (denoising) process starting from Gaussian noise. It
saves a real-vs-synthetic comparison plot, a JSON file of standardized
evaluation metrics, and the trained model weights, all under the resolved
output directory. Run `python Diffusion_ProofOfConcept.py --help` for the
full list of command-line options.
"""
import os
import sys
import math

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


class SinusoidalPositionEmbeddings(nn.Module):
    """Maps an integer diffusion time step to a fixed-size sinusoidal embedding (as in Transformer positional encodings), giving the denoising network a continuous, differentiable representation of "how noisy" the input currently is."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        """Return a (batch, dim) embedding of the integer time steps `time`: sines and cosines at geometrically spaced frequencies."""
        device = time.device
        half_dim = self.dim // 2
        # Frequencies decay geometrically from 1 to 1/10000 across the half-dimension.
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None].float() * embeddings[None, :]
        return torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)


class DenoisingNet(nn.Module):
    """
    Plain (non-U-Net) 1D convolutional denoiser: a 4-layer Conv1d stack that
    predicts the noise component of a noisy window x_t, given the window and
    its diffusion time step t. The time-step embedding is projected to each
    layer's channel width and added to that layer's feature map, so every
    layer is aware of the current noise level.
    """
    def __init__(self, time_dim=64):
        super().__init__()
        self.time_embed = SinusoidalPositionEmbeddings(time_dim)
        self.te1 = nn.Linear(time_dim, 64)
        self.te2 = nn.Linear(time_dim, 128)
        self.te3 = nn.Linear(time_dim, 64)

        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(128, 64, kernel_size=5, padding=2)
        self.conv4 = nn.Conv1d(64, 1, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x, t):
        """Predict the noise contained in `x` (batch, 1, length) at diffusion steps `t` (batch,); the output has the shape of `x`."""
        t_emb = self.time_embed(t)
        # Each hidden layer adds its own projection of the time embedding,
        # broadcast along the length axis, before the nonlinearity.
        x = self.relu(self.conv1(x) + self.te1(t_emb).unsqueeze(2))
        x = self.relu(self.conv2(x) + self.te2(t_emb).unsqueeze(2))
        x = self.relu(self.conv3(x) + self.te3(t_emb).unsqueeze(2))
        return self.conv4(x)


def main():
    """Train the denoiser on one fault class, sample synthetic windows with the reverse process and save plot, metrics and weights."""
    # Build the shared CLI parser and add diffusion-specific options.
    parser = cu.build_arg_parser(default_epochs=1500, default_batch_size=32,
                                  default_fault_class="Spikes",
                                  description="Simple 1D DDPM fault-telemetry generator")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--timesteps", type=int, default=100, help="Number of diffusion steps T.")
    args = parser.parse_args()

    cu.set_seed(args.seed)
    device = cu.get_device(args.cpu)
    out_dir = cu.resolve_out_dir(args, __file__)
    print(f"Using device: {device}")

    data = cu.load_fault_windows(args.dataset, args.fault_class, args.dataset_root)
    data = cu.augment_if_scarce(data, threshold=args.augment_threshold, seed=args.seed)
    num_samples, seq_length = data.shape
    # Diffusion models work best when data is centered around 0: map [0,1] -> [-1,1]
    tensor_data = cu.prepare_tensor_data(data, device, transform=lambda t: t * 2.0 - 1.0)

    # Precompute the fixed forward-process noise schedule: beta is the
    # per-step noise variance, alpha_bar is the cumulative product of
    # (1 - beta), used to directly sample x_t from x_0 at any step.
    T = args.timesteps
    beta = torch.linspace(0.0001, 0.02, T, device=device)
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)

    model = DenoisingNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Mixed precision is enabled only where the device supports it.
    use_amp = cu.amp_enabled(device, args.amp)
    scaler = cu.make_grad_scaler(use_amp)
    print(f"Mixed precision (AMP): {'ON' if use_amp else 'OFF'}")

    print(f"\nStarting Diffusion Training on {num_samples} real '{args.fault_class}' windows...")
    # Epoch loop: each epoch shuffles the data and iterates over mini-batches,
    # accumulating the total loss as a GPU-resident tensor and converting to
    # a Python scalar only when printed, to avoid a per-batch blocking
    # synchronization.
    for epoch in range(args.epochs):
        indices = torch.randperm(num_samples)
        epoch_loss = torch.zeros((), device=device)
        num_batches = 0

        for i in range(0, num_samples, args.batch_size):
            x_0 = cu.to_device(tensor_data[indices[i:i + args.batch_size]], device).unsqueeze(1)
            b_size = x_0.size(0)

            # Sample a random diffusion step per example and the noise added
            # at that step, then build the noisy input x_t in closed form
            # (the standard DDPM forward-process shortcut).
            t = torch.randint(0, T, (b_size,), device=device)
            noise = torch.randn_like(x_0)
            a_bar_t = alpha_bar[t].view(-1, 1, 1)
            x_t = torch.sqrt(a_bar_t) * x_0 + torch.sqrt(1 - a_bar_t) * noise

            # Train the network to predict the noise that was added, which
            # is the standard DDPM training objective.
            optimizer.zero_grad(set_to_none=True)
            with cu.autocast_ctx(device, use_amp):
                predicted_noise = model(x_t, t)
                loss = nn.functional.mse_loss(predicted_noise, noise)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.detach()
            num_batches += 1

        # Periodically report the average per-batch loss for the epoch;
        # this is the only point where .item() is called.
        if (epoch + 1) % 100 == 0 or epoch == 0:
            avg_loss = (epoch_loss / num_batches).item()
            print(f"Epoch [{epoch+1}/{args.epochs}] | Loss: {avg_loss:.4f}")

    print("Diffusion Training completed!\n")

    # Synthetic sample generation via the reverse diffusion process: start
    # from pure Gaussian noise and iteratively denoise from t=T-1 down to
    # t=0, using the trained network's noise prediction at each step.
    model.eval()
    with torch.no_grad():
        x = torch.randn((args.n_synth, 1, seq_length), device=device)
        for t_step in reversed(range(T)):
            t_tensor = torch.full((args.n_synth,), t_step, dtype=torch.long, device=device)
            predicted_noise = model(x, t_tensor)
            alpha_t, alpha_bar_t = alpha[t_step], alpha_bar[t_step]
            # No noise is injected at the last step (t = 0).
            noise = torch.randn_like(x) if t_step > 0 else torch.zeros_like(x)
            x = (1 / torch.sqrt(alpha_t)) * (x - ((1 - alpha_t) / torch.sqrt(1 - alpha_bar_t)) * predicted_noise)
            x = x + torch.sqrt(beta[t_step]) * noise
        # Undo the [0,1] -> [-1,1] mapping applied to the training data.
        synthetic_waves = ((x.squeeze(1).cpu().numpy() + 1.0) / 2.0).clip(0, 1)

    # Save a comparison plot, compute standardized evaluation metrics, and
    # persist metrics and model weights.
    real_waves = data[:5]
    output_img = os.path.join(out_dir, f"Diffusion_Results_{args.fault_class}.png")
    cu.plot_real_vs_synthetic(real_waves, synthetic_waves, args.fault_class, output_img)

    results = cu.evaluate_synthetic_quality(data, synthetic_waves, label=f"Diffusion — {args.fault_class}", seed=args.seed)
    cu.save_metrics_json(results, os.path.join(out_dir, f"Diffusion_Metrics_{args.fault_class}.json"))

    model_path = os.path.join(out_dir, f"Diffusion_Model_{args.fault_class}.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Model weights saved to: {model_path}")


if __name__ == "__main__":
    # Convert expected setup/runtime errors into a clean error message and
    # non-zero exit code instead of a full traceback.
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[Diffusion_ProofOfConcept] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
