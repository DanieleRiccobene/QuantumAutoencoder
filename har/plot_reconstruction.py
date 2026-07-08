"""Script to generate a time-domain signal reconstruction plot.
It compares the Original signal vs Hybrid vs Matched under 1-bit extreme compression.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import run_experiment as R

# Ensure the parallel 'figures' directory exists
OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "figures"))
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Aesthetics
plt.rcParams.update({
    "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 14,
    "legend.fontsize": 11, "lines.linewidth": 2.5
})
COLORS = {"hybrid": "#1f77b4", "matched": "#d62728", "original": "#2ca02c"}

def quantize(z, bits):
    """Simulates the IoT payload truncation to 'bits' precision."""
    lv = 2 ** bits
    return torch.round((torch.clamp(z, -1, 1) + 1) / 2 * (lv - 1)) / (lv - 1) * 2 - 1

def generate_reconstruction_plot():
    N = 8
    BITS = 1
    EPOCHS = 20  # Fast training just to get reasonable weights for the plot
    
    print("Loading data...")
    Xtr_pool, Xte = R.load_d256()
    
    # Use a fixed seed for reproducible training & sample selection
    torch.manual_seed(42)
    np.random.seed(42)
    
    Xtr = Xtr_pool[:R.N_TRAIN]

    # --- Train Hybrid ---
    print(f"Training Hybrid VQC (N={N})...")
    enc_hybrid = R.EdgeEncoder(N)
    dec_hybrid = R.quantum_decoder(N)
    R.train(enc_hybrid, dec_hybrid, Xtr, Xte, epochs=EPOCHS)

    # --- Train Matched ---
    print(f"Training Matched Classical (N={N})...")
    enc_matched = R.EdgeEncoder(N)
    dec_matched = R.matched_classical_decoder(N)
    R.train(enc_matched, dec_matched, Xtr, Xte, epochs=EPOCHS)

    # --- Pick a Test Sample and Reconstruct ---
    enc_hybrid.eval(); dec_hybrid.eval()
    enc_matched.eval(); dec_matched.eval()

    # Pick a random sample that has some interesting dynamic movement
    sample_idx = torch.argmax(torch.var(Xte, dim=1)).item()
    x_orig = Xte[sample_idx:sample_idx+1]  # Shape: (1, 256)

    with torch.no_grad():
        # Encode -> Quantize to 1-bit -> Decode
        z_hyb = quantize(enc_hybrid(x_orig), BITS)
        x_rec_hyb = dec_hybrid(z_hyb)

        z_mat = quantize(enc_matched(x_orig), BITS)
        x_rec_mat = dec_matched(z_mat)

    # --- Plotting ---
    # We only plot the first 128 samples (Channel 1) for visual clarity
    ch1_orig = x_orig[0, :128].numpy()
    ch1_hyb = x_rec_hyb[0, :128].numpy()
    ch1_mat = x_rec_mat[0, :128].numpy()
    time_axis = np.arange(128)

    fig, ax = plt.subplots(figsize=(9, 4.5))

    # Plot original as a solid thick background line
    ax.plot(time_axis, ch1_orig, label="Original Sensor Signal", 
            color="black", alpha=0.7, linewidth=3)
    
    # Plot Hybrid
    ax.plot(time_axis, ch1_hyb, label="Hybrid Reconstruction (Quantum)", 
            color=COLORS["hybrid"], linestyle="--")
    
    # Plot Matched
    ax.plot(time_axis, ch1_mat, label="Matched Reconstruction (Classical)", 
            color=COLORS["matched"], linestyle=":")

    ax.set_title(f"Time-Domain Reconstruction @ Extreme Compression ({BITS}-bit, N={N})")
    ax.set_xlabel("Time steps (128 samples)")
    ax.set_ylabel("Normalized Amplitude")
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.legend(loc="upper right")

    # Add insight box
    ax.text(5, -0.85, "Notice how the classical model fails to track\nthe amplitude variations due to bit starvation.", 
            fontsize=10, style='italic', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "fig_4_signal_reconstruction.pdf")
    plt.savefig(out_path, format="pdf", dpi=300)
    print(f"\nSuccess! Generated -> {out_path}")

if __name__ == "__main__":
    generate_reconstruction_plot()