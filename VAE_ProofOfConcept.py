import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import os

# Set default font and line widths (similar to MATLAB)
plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 16,
    'axes.titlesize': 18,
    'axes.linewidth': 2,
    'lines.linewidth': 2
})

# ==========================================
# 1. TOY DATASET GENERATION
# ==========================================
# Create a dataset of 1000 simulated telemetry sequences: noisy sine waves 
# with random phase and amplitude. Each wave has 100 samples (1D).

num_samples = 1000
seq_length = 100
x = np.linspace(0, 4 * np.pi, seq_length)

# Dataset: [num_samples, seq_length]
data = np.zeros((num_samples, seq_length))

for i in range(num_samples):
    amp = np.random.uniform(0.5, 1.5)
    phase = np.random.uniform(0, 2 * np.pi)
    noise = np.random.normal(0, 0.1, seq_length)
    data[i, :] = amp * np.sin(x + phase) + noise

# Convert to PyTorch tensors (Float)
tensor_data = torch.tensor(data, dtype=torch.float32)

# ==========================================
# 2. VAE MODEL DEFINITION
# ==========================================
class SimpleVAE(nn.Module):
    def __init__(self, input_dim=100, hidden_dim=64, latent_dim=8):
        super(SimpleVAE, self).__init__()
        
        # ENCODER: Compresses the time series into a latent space (mu, logvar)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)
        
        # DECODER: Reconstructs the time series from the latent vector
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        
    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std) # Sample from standard normal distribution
        return mu + eps * std
        
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstructed_x = self.decode(z)
        return reconstructed_x, mu, logvar

# ==========================================
# 3. LOSS FUNCTION AND TRAINING
# ==========================================
def vae_loss(recon_x, x, mu, logvar):
    # Reconstruction loss (Mean Squared Error)
    MSE = nn.functional.mse_loss(recon_x, x, reduction='sum')
    # Kullback-Leibler Divergence (regularizes the latent space)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return MSE + KLD

model = SimpleVAE(input_dim=seq_length, hidden_dim=64, latent_dim=8)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

epochs = 300
batch_size = 64

print("Starting VAE Training...")
for epoch in range(epochs):
    # Shuffle data for each epoch
    indices = torch.randperm(num_samples)
    epoch_loss = 0
    
    for i in range(0, num_samples, batch_size):
        batch_idx = indices[i:i+batch_size]
        batch = tensor_data[batch_idx]
        
        optimizer.zero_grad()
        recon_batch, mu, logvar = model(batch)
        loss = vae_loss(recon_batch, batch, mu, logvar)
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        
    if (epoch+1) % 50 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss / num_samples:.4f}")

print("Training completed!\n")

# ==========================================
# 4. SYNTHETIC TELEMETRY GENERATION
# ==========================================
# Generate 5 new waves by sampling randomly from the latent space (Z ~ N(0,1))
model.eval()
with torch.no_grad():
    z_random = torch.randn(5, 8) # 5 samples, latent dimension 8
    synthetic_waves = model.decode(z_random).numpy()

# ==========================================
# 5. VISUALIZE RESULTS
# ==========================================
real_waves = data[:5] # Take 5 real waves from the dataset

plt.figure(figsize=(12, 6))

# Plot Real Waves (Ground Truth)
plt.subplot(1, 2, 1)
for i in range(5):
    plt.plot(x, real_waves[i], label=f'Real Wave {i+1}')
plt.title("Real Data (Simulated Sensors)")
plt.xlabel("Time")
plt.ylabel("Telemetry Value")
plt.grid(True)

# Plot Generated Waves (Synthetic)
plt.subplot(1, 2, 2)
for i in range(5):
    plt.plot(x, synthetic_waves[i], linestyle='--', label=f'Synthetic Wave {i+1}')
plt.title("VAE Generated Data (Synthetic)")
plt.xlabel("Time")
plt.grid(True)

plt.tight_layout()
output_img = "VAE_Results.png"
plt.savefig(output_img)
print(f"Results saved to: {os.path.abspath(output_img)}")
plt.show(block=True)

# Prevent the console window from closing immediately when double-clicking
input("Press ENTER to exit...")
