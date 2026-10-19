"""
TimeGAN (Yoon, Jarrett & van der Schaar, NeurIPS 2019) for synthetic
fault-telemetry generation.

Unlike the plain GAN/WGAN, TimeGAN learns an embedding space for the time
series (Embedder/Recovery autoencoder) and trains the Generator to be
supervised step-by-step in that latent space (Supervisor network), in
addition to the usual adversarial signal (Discriminator). This combination
is designed to preserve temporal dynamics (autocorrelation, drift/trend
shape) better than a plain GAN, which only matches the marginal
per-timestep distribution.

Training follows the method's three-phase procedure:
  1) Embedder/Recovery pretraining (autoencoder reconstruction).
  2) Supervisor pretraining (teacher-forced next-latent-step prediction).
  3) Joint adversarial training of Generator, Supervisor, Discriminator, and
     Embedder/Recovery together, with the standard trick of skipping the
     Discriminator update when it already dominates the Generator (its loss
     falls below a threshold) to keep training stable.

The script loads real fault-telemetry windows for a chosen dataset/fault
class, runs the three training phases, then generates synthetic windows with
the trained model. It saves a real-vs-synthetic comparison plot, a JSON file
of standardized evaluation metrics, and the trained model weights, all under
the resolved output directory. Run `python TimeGAN_ProofOfConcept.py --help`
for the full list of command-line options.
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


# TimeGAN component networks (all GRU-based)
class RNNBlock(nn.Module):
    """Shared GRU -> Linear -> activation block used by all 5 TimeGAN networks."""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, out_activation=None):
        super().__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.out_activation = out_activation

    def forward(self, x):
        # The recurrent layer returns the hidden state at every time step,
        # so the output keeps the (batch, seq_len, features) layout.
        h, _ = self.rnn(x)
        out = self.fc(h)
        if self.out_activation is not None:
            out = self.out_activation(out)
        return out


class TimeGAN(nn.Module):
    """Container for the five TimeGAN component networks: embedder, recovery, generator, supervisor and discriminator, all sharing the same GRU-based RNNBlock structure."""
    def __init__(self, feature_dim=1, hidden_dim=24, num_layers=3, z_dim=None):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.z_dim = z_dim or feature_dim

        # Embedder/recovery map between data space and latent space;
        # generator/supervisor operate in latent space (the supervisor is one
        # layer shallower); the discriminator scores latent sequences with a
        # raw logit.
        self.embedder = RNNBlock(feature_dim, hidden_dim, hidden_dim, num_layers, nn.Sigmoid())
        self.recovery = RNNBlock(hidden_dim, hidden_dim, feature_dim, num_layers, nn.Sigmoid())
        self.generator = RNNBlock(self.z_dim, hidden_dim, hidden_dim, num_layers, nn.Sigmoid())
        self.supervisor = RNNBlock(hidden_dim, hidden_dim, hidden_dim, max(1, num_layers - 1), nn.Sigmoid())
        self.discriminator = RNNBlock(hidden_dim, hidden_dim, 1, num_layers, out_activation=None)


def main():
    """Run the three TimeGAN training phases on one fault class, then generate synthetic windows, evaluate them and save plot, metrics and weights."""
    # Build the shared CLI parser and add TimeGAN-specific options.
    parser = cu.build_arg_parser(default_epochs=1000, default_batch_size=32,
                                  default_fault_class="Spikes",
                                  description="TimeGAN fault-telemetry generator (Yoon et al. 2019)")
    parser.add_argument("--hidden-dim", type=int, default=24, help="Latent embedding width.")
    parser.add_argument("--num-layers", type=int, default=3, help="GRU depth for embedder/generator/discriminator.")
    parser.add_argument("--pretrain-epochs", type=int, default=500,
                         help="Epochs for embedder-autoencoder AND supervisor pretraining (each phase).")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=1.0, help="Weight of the unsupervised (adversarial) generator loss.")
    parser.add_argument("--d-threshold", type=float, default=0.15,
                         help="Skip the discriminator update when its loss falls below this (prevents D from dominating G).")
    args = parser.parse_args()

    cu.set_seed(args.seed)
    device = cu.get_device(args.cpu)
    out_dir = cu.resolve_out_dir(args, __file__)
    print(f"Using device: {device}")

    # Load the real fault windows and augment them if the class is scarce.
    data = cu.load_fault_windows(args.dataset, args.fault_class, args.dataset_root)
    data = cu.augment_if_scarce(data, threshold=args.augment_threshold, seed=args.seed)
    num_samples, seq_length = data.shape

    # TimeGAN operates on (batch, seq_len, features) tensors; the windows are
    # univariate, so a trailing feature axis of size 1 is added.
    tensor_data = cu.prepare_tensor_data(data[:, :, np.newaxis], device)

    model = TimeGAN(feature_dim=1, hidden_dim=args.hidden_dim, num_layers=args.num_layers).to(device)

    # One optimizer per training role: autoencoder, generator with supervisor
    # (joint phase), discriminator, and supervisor alone (pretraining phase).
    opt_er = optim.Adam(list(model.embedder.parameters()) + list(model.recovery.parameters()), lr=args.lr)
    opt_gs = optim.Adam(list(model.generator.parameters()) + list(model.supervisor.parameters()), lr=args.lr)
    opt_d = optim.Adam(model.discriminator.parameters(), lr=args.lr)
    opt_s = optim.Adam(model.supervisor.parameters(), lr=args.lr)

    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()

    def get_batches():
        """Yield shuffled mini-batches of the training data for one epoch, skipping any degenerate tail batch of size < 2."""
        indices = torch.randperm(num_samples)
        for i in range(0, num_samples, args.batch_size):
            idx = indices[i:i + args.batch_size]
            if len(idx) < 2:
                continue
            yield cu.to_device(tensor_data[idx], device)

    # Phase 1: Embedder/Recovery autoencoder pretraining. The embedder maps
    # raw windows to a latent sequence and the recovery network maps them
    # back; training minimizes the reconstruction error, independent of the
    # adversarial components.
    print(f"\n[Phase 1/3] Embedder-Recovery pretraining ({args.pretrain_epochs} epochs)...")
    for epoch in range(args.pretrain_epochs):
        # Accumulate the epoch loss on the GPU and convert to a scalar only
        # when reporting, to avoid a per-batch synchronization.
        total_loss = torch.zeros((), device=device)
        n_batches = 0
        for x in get_batches():
            opt_er.zero_grad(set_to_none=True)
            h = model.embedder(x)
            x_tilde = model.recovery(h)
            loss = mse(x_tilde, x)
            loss.backward()
            opt_er.step()
            total_loss += loss.detach()
            n_batches += 1
        if (epoch + 1) % 100 == 0 or epoch == 0:
            avg_loss = (total_loss / max(n_batches, 1)).item()
            print(f"  Epoch [{epoch+1}/{args.pretrain_epochs}] | Reconstruction MSE: {avg_loss:.5f}")

    # Phase 2: Supervisor pretraining. With the embedder frozen, the
    # supervisor learns to predict the next latent step from the real latent
    # sequence (teacher forcing), so it starts phase 3 already able to model
    # the latent-space dynamics.
    print(f"\n[Phase 2/3] Supervisor pretraining ({args.pretrain_epochs} epochs)...")
    for epoch in range(args.pretrain_epochs):
        total_loss = torch.zeros((), device=device)
        n_batches = 0
        for x in get_batches():
            opt_s.zero_grad(set_to_none=True)
            with torch.no_grad():
                h = model.embedder(x)
            h_hat_supervise = model.supervisor(h)
            # predict h[t+1] from h[:t+1]
            loss = mse(h_hat_supervise[:, :-1, :], h[:, 1:, :])
            loss.backward()
            opt_s.step()
            total_loss += loss.detach()
            n_batches += 1
        if (epoch + 1) % 100 == 0 or epoch == 0:
            avg_loss = (total_loss / max(n_batches, 1)).item()
            print(f"  Epoch [{epoch+1}/{args.pretrain_epochs}] | Supervised MSE: {avg_loss:.5f}")

    # Phase 3: joint adversarial training of all five networks together.
    print(f"\n[Phase 3/3] Joint adversarial training ({args.epochs} epochs)...")
    for epoch in range(args.epochs):
        # d_loss_total stays a running Python float because its per-batch
        # value (d_loss_val below) is needed immediately for the
        # discriminator-update decision, so a synchronization already occurs
        # every batch regardless; g_loss_total/e_loss_total are only used for
        # reporting, so they are accumulated as GPU-resident tensors instead.
        d_loss_total = 0.0
        g_loss_total = torch.zeros((), device=device)
        e_loss_total = torch.zeros((), device=device)
        n_batches = 0
        for x in get_batches():
            b_size = x.size(0)
            # Uniform noise sequence driving the generator (one latent input per time step).
            z = torch.rand(b_size, seq_length, model.z_dim, device=device)

            # Generator + Supervisor update, performed twice per batch (the
            # standard TimeGAN trick to keep the generator competitive with
            # the discriminator).
            for _ in range(2):
                opt_gs.zero_grad(set_to_none=True)
                h = model.embedder(x)
                e_hat = model.generator(z)          # generator output in latent space, from noise
                h_hat = model.supervisor(e_hat)      # supervisor-refined generated latent sequence
                h_hat_supervise = model.supervisor(h)  # supervisor prediction from the real latent sequence

                y_fake = model.discriminator(h_hat)
                y_fake_e = model.discriminator(e_hat)

                # Unsupervised (adversarial) loss: the discriminator should
                # classify generated latent sequences as real, both before
                # (e_hat) and after (h_hat) supervisor refinement.
                g_loss_u = bce(y_fake, torch.ones_like(y_fake))
                g_loss_u_e = bce(y_fake_e, torch.ones_like(y_fake_e))
                # Supervised loss: next-step prediction error in latent space.
                g_loss_s = mse(h_hat_supervise[:, :-1, :], h[:, 1:, :])

                # Moment-matching loss on the reconstructed signal: penalize
                # the generator if the standard deviation and mean of its
                # output differ from those of the real batch.
                x_hat = model.recovery(h_hat)
                g_loss_v1 = torch.mean(torch.abs(
                    torch.sqrt(x_hat.var(dim=0) + 1e-6) - torch.sqrt(x.var(dim=0) + 1e-6)
                ))
                g_loss_v2 = torch.mean(torch.abs(x_hat.mean(dim=0) - x.mean(dim=0)))
                g_loss_v = g_loss_v1 + g_loss_v2

                # Weighted sum following the reference TimeGAN formulation:
                # the supervised and moment terms carry a weight of 100, and
                # the pre-supervisor adversarial term a reduced weight.
                g_loss = args.gamma * g_loss_u + args.gamma * 0.1 * g_loss_u_e + \
                    100 * torch.sqrt(g_loss_s + 1e-8) + 100 * g_loss_v
                g_loss.backward()
                opt_gs.step()

                # Embedder/Recovery refinement: continue minimizing the
                # reconstruction error while also incorporating the
                # supervised loss, so the latent space stays both reversible
                # and predictable.
                opt_er.zero_grad(set_to_none=True)
                h = model.embedder(x)
                x_tilde = model.recovery(h)
                h_hat_supervise = model.supervisor(h)
                e_loss_t0 = mse(x_tilde, x)
                g_loss_s_embed = mse(h_hat_supervise[:, :-1, :], h[:, 1:, :])
                e_loss = 10 * torch.sqrt(e_loss_t0 + 1e-8) + 0.1 * g_loss_s_embed
                e_loss.backward()
                opt_er.step()

            # Discriminator update: classify real latent sequences as real
            # and both generator outputs (pre- and post-supervisor) as fake.
            # The latent sequences are recomputed without gradient tracking,
            # since the other networks are not updated in this step.
            with torch.no_grad():
                h = model.embedder(x)
                e_hat = model.generator(z)
                h_hat = model.supervisor(e_hat)

            opt_d.zero_grad(set_to_none=True)
            y_real = model.discriminator(h)
            y_fake = model.discriminator(h_hat.detach())
            y_fake_e = model.discriminator(e_hat.detach())

            d_loss = bce(y_real, torch.ones_like(y_real)) + \
                bce(y_fake, torch.zeros_like(y_fake)) + \
                args.gamma * bce(y_fake_e, torch.zeros_like(y_fake_e))

            # The discriminator loss value is needed immediately to decide
            # whether to skip this update (so the discriminator does not
            # overpower the generator), which requires a synchronization here.
            d_loss_val = d_loss.item()
            if d_loss_val > args.d_threshold:
                d_loss.backward()
                opt_d.step()

            d_loss_total += d_loss_val
            g_loss_total += g_loss.detach()
            e_loss_total += e_loss.detach()
            n_batches += 1

        # Epoch averages of the discriminator, generator and embedder losses.
        if (epoch + 1) % 100 == 0 or epoch == 0:
            avg_g_loss = (g_loss_total / max(n_batches, 1)).item()
            avg_e_loss = (e_loss_total / max(n_batches, 1)).item()
            print(f"  Epoch [{epoch+1}/{args.epochs}] | D: {d_loss_total/max(n_batches,1):.4f} "
                  f"| G: {avg_g_loss:.4f} | E: {avg_e_loss:.4f}")

    print("\nTimeGAN training completed!\n")

    # Synthetic sample generation: sample noise, run it through
    # generator -> supervisor -> recovery to obtain windows in the original
    # data space, then clip to the valid [0, 1] range.
    model.eval()
    with torch.no_grad():
        z = torch.rand(args.n_synth, seq_length, model.z_dim, device=device)
        e_hat = model.generator(z)
        h_hat = model.supervisor(e_hat)
        x_hat = model.recovery(h_hat)
        synthetic_waves = x_hat.squeeze(-1).cpu().numpy().clip(0, 1)

    # Save a comparison plot, compute the standardized evaluation metrics,
    # and persist metrics and model weights to the output directory.
    real_waves = data[:5]
    output_img = os.path.join(out_dir, f"TimeGAN_Results_{args.fault_class}.png")
    cu.plot_real_vs_synthetic(real_waves, synthetic_waves, args.fault_class, output_img)

    results = cu.evaluate_synthetic_quality(data, synthetic_waves, label=f"TimeGAN — {args.fault_class}", seed=args.seed)
    cu.save_metrics_json(results, os.path.join(out_dir, f"TimeGAN_Metrics_{args.fault_class}.json"))

    model_path = os.path.join(out_dir, f"TimeGAN_Model_{args.fault_class}.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Model weights saved to: {model_path}")


if __name__ == "__main__":
    # Convert expected setup/runtime errors into a clean error message and
    # non-zero exit code instead of a full traceback.
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[TimeGAN_ProofOfConcept] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
