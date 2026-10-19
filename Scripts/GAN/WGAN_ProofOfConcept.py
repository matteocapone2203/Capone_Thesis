"""
WGAN-GP (Wasserstein GAN with Gradient Penalty) for synthetic fault-telemetry
generation.

Compared to a standard GAN, the Wasserstein loss with a gradient-penalty
regularizer trains more stably on small, mode-narrow fault classes where a
vanilla adversarial loss is prone to mode collapse. The script loads real
fault-telemetry windows for a chosen dataset/fault class, trains a
convolutional generator against a critic (instead of a discriminator) using
the Wasserstein distance plus gradient penalty, then generates synthetic
windows with the trained generator. It saves a real-vs-synthetic comparison
plot, a JSON file of standardized evaluation metrics, and the generator and
critic weights to the resolved output directory. Run
`python WGAN_ProofOfConcept.py --help` for the full list of command-line
options.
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


class Generator(nn.Module):
    """
    Length-adaptive 1D generator: an Upsample+Conv1d stack sized dynamically
    from seq_length, finished with a linear interpolation to the exact
    target length, so the same architecture works for windows of very
    different lengths.
    """
    def __init__(self, latent_dim=32, seq_length=250, base_ch=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.seq_length = seq_length
        self.init_size = 16

        # Number of doubling upsample stages needed to reach seq_length.
        n_stages = max(1, math.ceil(math.log2(max(seq_length / self.init_size, 1.0))))
        self.fc_in = nn.ConvTranspose1d(latent_dim, base_ch, kernel_size=self.init_size, stride=1, padding=0)

        # Progressive upsampling stack: each stage doubles the sequence
        # length and halves the channel count (down to a floor of 16).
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
        # progressively, then resize to the exact target length. The sigmoid
        # keeps the output in the [0, 1] range of the normalized windows.
        x = torch.relu(self.fc_in(z.unsqueeze(2)))
        x = self.upsample_stack(x)
        x = self.out_conv(x)
        x = nn.functional.interpolate(x, size=self.seq_length, mode='linear', align_corners=False)
        return torch.sigmoid(x).squeeze(1)


class Critic(nn.Module):
    """1D convolutional critic (WGAN terminology for the discriminator) that outputs an unbounded real-valued score rather than a probability, as required by the Wasserstein loss."""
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
        self.fc = nn.Linear(flat, 1)  # raw score, no Sigmoid

    def forward(self, x):
        # Input windows of shape (batch, seq_length) get a channel axis for Conv1d.
        return self.fc(self.net(x.unsqueeze(1))).squeeze(1)


def compute_gradient_penalty(critic, real_samples, fake_samples, device):
    """
    Compute the WGAN-GP gradient-penalty term: the critic's output gradient,
    evaluated at random linear interpolations between real and fake samples,
    is penalized for deviating from unit norm. This enforces the
    1-Lipschitz constraint the Wasserstein distance requires, without the
    hard weight clipping used by earlier WGAN variants.
    """
    # One interpolation coefficient per sample, shared across the time axis.
    alpha = torch.rand(real_samples.size(0), 1, device=device)
    interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)
    d_interpolates = critic(interpolates)
    grad_outputs = torch.ones_like(d_interpolates, device=device)
    # create_graph keeps the gradient differentiable, since the penalty itself is backpropagated.
    gradients = torch.autograd.grad(
        outputs=d_interpolates, inputs=interpolates, grad_outputs=grad_outputs,
        create_graph=True, retain_graph=True, only_inputs=True,
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    return ((gradients.norm(2, dim=1) - 1) ** 2).mean()


def main():
    """Train the critic/generator pair with the WGAN-GP objective on one fault class, then generate synthetic windows, evaluate them and save plot, metrics and weights."""
    # Build the shared CLI parser and add WGAN-GP-specific options.
    parser = cu.build_arg_parser(default_epochs=1500, default_batch_size=32,
                                  default_fault_class="Spikes",
                                  description="WGAN-GP fault-telemetry generator")
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lambda-gp", type=float, default=10.0)
    parser.add_argument("--n-critic", type=int, default=5)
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
    critic = Critic(seq_length=seq_length).to(device)

    # Adam without first-moment momentum (beta1 = 0), the setting
    # recommended for WGAN-GP training.
    optimizer_G = optim.Adam(gen.parameters(), lr=args.lr, betas=(0.0, 0.9))
    optimizer_C = optim.Adam(critic.parameters(), lr=args.lr, betas=(0.0, 0.9))

    # The gradient-penalty term requires a second-order (double) backward
    # pass, which is not numerically safe to combine with mixed-precision
    # autocast/GradScaler, so AMP is intentionally left disabled for
    # training here regardless of the --no-amp flag.
    if cu.amp_enabled(device, args.amp):
        print("Mixed precision (AMP): OFF (disabled for WGAN-GP's gradient-penalty backward)")

    print(f"\nStarting WGAN-GP Training on {num_samples} real '{args.fault_class}' windows...")
    # Epoch loop: each epoch shuffles the data and updates the critic on
    # every batch, updating the generator only once every n_critic critic
    # updates (the standard WGAN-GP training ratio).
    for epoch in range(args.epochs):
        indices = torch.randperm(num_samples)
        # Accumulate losses as GPU-resident tensors, converting to Python
        # scalars only once per epoch when printed, to avoid a per-batch
        # blocking synchronization.
        c_loss_total = torch.zeros((), device=device)
        g_loss_total = torch.zeros((), device=device)
        num_batches = g_updates = 0

        for i in range(0, num_samples, args.batch_size):
            batch_idx = indices[i:i + args.batch_size]
            real_batch = cu.to_device(tensor_data[batch_idx], device)
            b_size = real_batch.size(0)
            if b_size < 2:
                continue  # skip a degenerate single-sample tail batch

            # Critic step: minimize the (negated) Wasserstein estimate plus
            # the gradient penalty, using the generator's current output
            # detached so gradients do not flow into the generator here.
            optimizer_C.zero_grad(set_to_none=True)
            z = torch.randn(b_size, args.latent_dim, device=device)
            fake_batch = gen(z)

            real_validity = critic(real_batch)
            fake_validity = critic(fake_batch.detach())
            gradient_penalty = compute_gradient_penalty(critic, real_batch.data, fake_batch.data, device)

            loss_C = -torch.mean(real_validity) + torch.mean(fake_validity) + args.lambda_gp * gradient_penalty
            loss_C.backward()
            optimizer_C.step()
            c_loss_total += loss_C.detach()
            num_batches += 1

            # Generator step, performed only every n_critic critic updates:
            # maximize the critic's score on generated samples. The latent
            # batch of the current critic step is reused, with a fresh
            # forward pass so that the graph reaches the generator weights.
            if num_batches % args.n_critic == 0:
                optimizer_G.zero_grad(set_to_none=True)
                fake_for_G = gen(z)
                loss_G = -torch.mean(critic(fake_for_G))
                loss_G.backward()
                optimizer_G.step()
                g_loss_total += loss_G.detach()
                g_updates += 1

        # Periodically report the average critic/generator loss for the
        # epoch; this is the only point where .item() is called.
        if (epoch + 1) % 100 == 0 or epoch == 0:
            avg_c_loss = (c_loss_total / max(num_batches, 1)).item()
            avg_g_loss = (g_loss_total / max(g_updates, 1)).item()
            print(f"Epoch [{epoch+1}/{args.epochs}] | C Loss: {avg_c_loss:.4f} "
                  f"| G Loss: {avg_g_loss:.4f}")

    print("WGAN-GP Training completed!\n")

    # Synthetic sample generation using the trained generator.
    gen.eval()
    with torch.no_grad():
        z_test = torch.randn(args.n_synth, args.latent_dim, device=device)
        synthetic_waves = gen(z_test).cpu().numpy()

    # Save a comparison plot, compute standardized evaluation metrics, and
    # persist model weights and metrics.
    real_waves = data[:5]
    output_img = os.path.join(out_dir, f"WGAN_Results_{args.fault_class}.png")
    cu.plot_real_vs_synthetic(real_waves, synthetic_waves, args.fault_class, output_img)

    results = cu.evaluate_synthetic_quality(data, synthetic_waves, label=f"WGAN-GP — {args.fault_class}", seed=args.seed)
    cu.save_metrics_json(results, os.path.join(out_dir, f"WGAN_Metrics_{args.fault_class}.json"))

    model_path = os.path.join(out_dir, f"WGAN_Generator_{args.fault_class}.pth")
    torch.save(gen.state_dict(), model_path)
    print(f"Generator weights saved to: {model_path}")

    critic_path = os.path.join(out_dir, f"WGAN_Critic_{args.fault_class}.pth")
    torch.save(critic.state_dict(), critic_path)
    print(f"Critic weights saved to: {critic_path} (used by XAI_ProofOfConcept.py)")


if __name__ == "__main__":
    # Convert expected setup/runtime errors into a clean error message and
    # non-zero exit code instead of a full traceback.
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[WGAN_ProofOfConcept] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
