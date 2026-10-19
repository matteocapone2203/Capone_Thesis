"""
DCGAN-style 1D convolutional GAN for synthetic fault-telemetry generation.

The script loads real fault-telemetry windows for a chosen dataset/fault
class (via common_utils), trains a convolutional generator/discriminator
pair with the standard adversarial (BCE) loss, then uses the trained
generator to produce synthetic windows. It saves a real-vs-synthetic
comparison plot, a JSON file of standardized evaluation metrics, and the
generator and discriminator weights, all under the resolved output
directory. Run `python GAN_ProofOfConcept.py --help` for the full list of
command-line options (dataset, fault class, training hyperparameters,
output directory, and so on).
"""
import os
import sys
import math
import argparse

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


# GAN model definition (1D convolutional)
class Generator(nn.Module):
    """
    Length-adaptive 1D generator: upsamples from a latent vector through a
    stack of nearest-neighbor upsampling plus Conv1d layers (which avoids the
    checkerboard artifacts associated with ConvTranspose1d), sized to reach
    at least `seq_length`, then a final linear interpolation snaps the output
    to the exact target length. This allows the same architecture to work
    for windows of very different lengths without hardcoding the output
    size.
    """
    def __init__(self, latent_dim=32, seq_length=250, base_ch=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.seq_length = seq_length
        self.init_size = 16

        # Number of upsampling stages needed to grow from init_size to at
        # least seq_length, doubling the length at each stage.
        n_stages = max(1, math.ceil(math.log2(max(seq_length / self.init_size, 1.0))))
        self.fc_in = nn.ConvTranspose1d(latent_dim, base_ch, kernel_size=self.init_size, stride=1, padding=0)

        # Progressive upsampling stack: each stage doubles the sequence
        # length and halves the channel count.
        layers = []
        ch = base_ch
        for _ in range(n_stages):
            out_ch = max(16, ch // 2)
            layers += [
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv1d(ch, out_ch, kernel_size=5, padding=2),
                nn.ReLU(True),
            ]
            ch = out_ch
        self.upsample_stack = nn.Sequential(*layers)
        self.out_conv = nn.Conv1d(ch, 1, kernel_size=3, padding=1)

    def forward(self, z):
        # Project the latent vector to an initial short sequence, upsample it
        # progressively, then resize to the exact target sequence length.
        x = torch.relu(self.fc_in(z.unsqueeze(2)))
        x = self.upsample_stack(x)
        x = self.out_conv(x)
        x = nn.functional.interpolate(x, size=self.seq_length, mode='linear', align_corners=False)
        return torch.sigmoid(x).squeeze(1)  # sharp saturation, well-suited to Spikes-style faults


class Discriminator(nn.Module):
    """1D convolutional discriminator that downsamples the input window through strided convolutions and outputs a single real/fake logit."""
    def __init__(self, seq_length=250):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
        )
        # Run a dummy forward pass to infer the flattened feature size,
        # since it depends on seq_length.
        with torch.no_grad():
            flat = self.net(torch.zeros(1, 1, seq_length)).shape[1]
        self.fc = nn.Linear(flat, 1)  # raw logits for BCEWithLogitsLoss

    def forward(self, x):
        # Input windows of shape (batch, seq_length) get a channel axis for Conv1d.
        return self.fc(self.net(x.unsqueeze(1))).squeeze(1)


def main():
    """Train the adversarial pair on one fault class, then generate synthetic windows, evaluate them and save plot, metrics and weights."""
    # Build the shared CLI parser and add GAN-specific options.
    parser = cu.build_arg_parser(default_epochs=3000, default_batch_size=32,
                                  default_fault_class="Bias",
                                  description="1D DCGAN fault-telemetry generator")
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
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

    gen = Generator(latent_dim=args.latent_dim, seq_length=seq_length).to(device)
    disc = Discriminator(seq_length=seq_length).to(device)

    # Adam with a reduced first-moment decay (beta1 = 0.5), the usual setting for adversarial training.
    optimizer_G = optim.Adam(gen.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(disc.parameters(), lr=args.lr, betas=(0.5, 0.999))
    criterion = nn.BCEWithLogitsLoss()

    # float16 autocast was found to overflow in the very first forward pass on
    # a freshly initialized network for the majority of random seeds tested on
    # this GPU, producing an unrecoverable NaN loss from the first epoch
    # onward; mixed precision is disabled here rather than risking the same
    # failure mode over a multi-thousand-epoch run.
    use_amp = False
    scaler_G = cu.make_grad_scaler(use_amp)
    scaler_D = cu.make_grad_scaler(use_amp)
    print(f"Mixed precision (AMP): {'ON' if use_amp else 'OFF (disabled: float16 overflow risk on fresh init)'}")

    print(f"\nStarting GAN Training on {num_samples} real '{args.fault_class}' windows...")
    # Epoch loop: each epoch shuffles the dataset and iterates over it in
    # mini-batches, alternating one discriminator update and one generator
    # update per batch.
    for epoch in range(args.epochs):
        indices = torch.randperm(num_samples)
        # Accumulate the epoch's total losses as GPU-resident tensors and
        # only convert to Python scalars when actually printed, so per-batch
        # values never force a blocking CPU/GPU synchronization.
        d_loss_total = torch.zeros((), device=device)
        g_loss_total = torch.zeros((), device=device)
        num_batches = 0

        for i in range(0, num_samples, args.batch_size):
            batch_idx = indices[i:i + args.batch_size]
            real_batch = cu.to_device(tensor_data[batch_idx], device)
            b_size = real_batch.size(0)
            if b_size < 2:
                continue  # skip a degenerate single-sample tail batch

            # Targets for the BCE loss: 1 for real windows, 0 for generated ones.
            real_labels = torch.ones(b_size, device=device)
            fake_labels = torch.zeros(b_size, device=device)

            # Discriminator step: classify real windows as real and
            # generator output (detached, so gradients don't flow into the
            # generator here) as fake.
            optimizer_D.zero_grad(set_to_none=True)
            with cu.autocast_ctx(device, use_amp):
                out_real = disc(real_batch)
                loss_real = criterion(out_real, real_labels)
                z = torch.randn(b_size, args.latent_dim, device=device)
                fake_batch = gen(z)
                out_fake = disc(fake_batch.detach())
                loss_fake = criterion(out_fake, fake_labels)
                loss_D = loss_real + loss_fake
            if not torch.isfinite(loss_D):
                raise RuntimeError(
                    f"Non-finite discriminator loss ({loss_D.item()}) at epoch {epoch + 1}, "
                    f"batch starting at sample {i}: training diverged. Stopping instead of "
                    f"continuing for the full schedule with an unrecoverable NaN model.")
            scaler_D.scale(loss_D).backward()
            scaler_D.step(optimizer_D)
            scaler_D.update()

            # Generator step: update the generator to make the discriminator
            # classify its output as real. The fake batch of the discriminator
            # step is reused, this time without detaching it.
            optimizer_G.zero_grad(set_to_none=True)
            with cu.autocast_ctx(device, use_amp):
                out_fake_G = disc(fake_batch)
                loss_G = criterion(out_fake_G, real_labels)
            if not torch.isfinite(loss_G):
                raise RuntimeError(
                    f"Non-finite generator loss ({loss_G.item()}) at epoch {epoch + 1}, "
                    f"batch starting at sample {i}: training diverged. Stopping instead of "
                    f"continuing for the full schedule with an unrecoverable NaN model.")
            scaler_G.scale(loss_G).backward()
            scaler_G.step(optimizer_G)
            scaler_G.update()

            d_loss_total += loss_D.detach()
            g_loss_total += loss_G.detach()
            num_batches += 1

        # Periodically report the average discriminator/generator loss for
        # the epoch; this is the only point where .item() forces a
        # synchronization.
        if (epoch + 1) % 500 == 0 or epoch == 0:
            avg_d_loss = (d_loss_total / max(num_batches, 1)).item()
            avg_g_loss = (g_loss_total / max(num_batches, 1)).item()
            print(f"Epoch [{epoch+1}/{args.epochs}] | D Loss: {avg_d_loss:.4f} "
                  f"| G Loss: {avg_g_loss:.4f}")

    print("GAN Training completed!\n")

    # Synthetic sample generation: sample latent vectors and run the trained
    # generator in evaluation mode (no gradient tracking).
    gen.eval()
    with torch.no_grad():
        z_test = torch.randn(args.n_synth, args.latent_dim, device=device)
        synthetic_waves = gen(z_test).cpu().numpy()

    # Save a comparison plot, compute the standardized evaluation metrics,
    # and persist model weights and metrics to the output directory.
    real_waves = data[:5]
    output_img = os.path.join(out_dir, f"GAN_Results_{args.fault_class}.png")
    cu.plot_real_vs_synthetic(real_waves, synthetic_waves, args.fault_class, output_img)

    results = cu.evaluate_synthetic_quality(data, synthetic_waves, label=f"GAN — {args.fault_class}", seed=args.seed)
    cu.save_metrics_json(results, os.path.join(out_dir, f"GAN_Metrics_{args.fault_class}.json"))

    model_path = os.path.join(out_dir, f"GAN_Generator_{args.fault_class}.pth")
    torch.save(gen.state_dict(), model_path)
    print(f"Generator weights saved to: {model_path}")

    disc_path = os.path.join(out_dir, f"GAN_Discriminator_{args.fault_class}.pth")
    torch.save(disc.state_dict(), disc_path)
    print(f"Discriminator weights saved to: {disc_path} (used by XAI_ProofOfConcept.py)")


if __name__ == "__main__":
    # Convert expected setup/runtime errors into a clean error message and
    # non-zero exit code instead of a full traceback.
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[GAN_ProofOfConcept] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
