import csv
import matplotlib.pyplot as plt
import numpy as np

# Load data from ablation_accuracy.csv
rows = list(csv.DictReader(open("results/ablation_accuracy.csv")))

# Empty dictionaries to store lists of nums for each model
accs, times = {}, {}
# Loop through every experiment run in CSV file
for r in rows:
    m = r["model"]
    accs.setdefault(m, []).append(float(r["final_accuracy"]))
    times.setdefault(m, []).append(float(r["train_time_s"]))

# Loop through each model to calculate mean and standard deviation
mean_acc = {m: np.mean(v) for m, v in accs.items()}
std_acc = {m: np.std(v, ddof=1) for m, v in accs.items()}
mean_t = {m: np.mean(v) for m, v in times.items()}
std_t = {m: np.std(v, ddof=1) for m, v in times.items()}

models = ["full", "bnn"]
labels = ["Full precision", "BNN (STE + clip)"]

# Create bar chart to compare avg test accuracy of two models
fig, ax = plt.subplots(figsize=(5, 4))
x = np.arange(len(models))
# Plot mean_acc, std_acc, and error bars
ax.bar(x, [mean_acc[m] for m in models],
       yerr=[std_acc[m] for m in models],
       capsize=6, color=["#7BC1D8", "#AA9DE4"], edgecolor="black")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("Test accuracy (%)")
ax.set_title("MNIST test accuracy (mean ± std over 3 seeds)")
ax.set_ylim(85, 100)
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
# Save plot
plt.savefig("results/test_accuracy_bar_chart.png", dpi=150)
plt.close()

# Create bar chart to compare avg training time of two models
fig, ax = plt.subplots(figsize=(5, 4))
# Plot mean_t, std_t, and error bars
ax.bar(x, [mean_t[m] for m in models],
       yerr=[std_t[m] for m in models],
       capsize=6, color=["#7BC1D8", "#AA9DE4"], edgecolor="black")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("Training time (s)")
ax.set_title("MNIST training time (mean ± std over 3 seeds)")
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
# Save plot
plt.savefig("results/training_time_bar_chart.png", dpi=150)
plt.close()

# Create line chart to compare test accuracy of both models over 10 training epochs for a single run (seed 25)
epochs   = list(range(1, 11))
full_acc = [96.48, 97.30, 97.64, 97.74, 97.78, 97.86, 97.93, 98.07, 97.80, 97.95]
bnn_acc  = [90.36, 91.46, 91.79, 91.72, 93.81, 92.59, 93.51, 93.34, 92.54, 92.23]

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(epochs, full_acc, marker="o", label="Full precision", color="#7BC1D8")
ax.plot(epochs, bnn_acc,  marker="s", label="BNN (STE + clip)", color="#AA9DE4")
ax.set_xlabel("Epoch"); ax.set_ylabel("Test accuracy (%)")
ax.set_title("Test accuracy per epoch (seed 25)")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
# Save plot
plt.savefig("results/seed_25_learning_curves.png", dpi=150)
plt.close()

print("Plots are saved in results folder")