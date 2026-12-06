# Full-Precision vs. BNN Ablation and Efficiency Profile

This report includes information about the quantitative ablation of full-precision MLP vs. BNN (STE + weight clipping) on MNIST, in addition to an efficiency profile (training time, memory, CPU utilization, parameter count). 

The raw data of the ablation results and memory and CPU logs can be found in:
- Accuracy and Training Time: `results/ablation_accuracy.csv`
- Memory and CPU: `logs/full_mem_cpu.log`, `logs/bnn_mem_cpu.log`


## Experimental Setup
Here are the training settings for this experiment:

| Setting | Value |
| :--- | :--- |
| Dataset | MNIST |
| Batch size | 100 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Number of epochs | 10 |
| Random seeds | 25, 30, 35 |
| Framework | PyTorch |


## Reproducibility
This experiment script initializes the following random seeds:
- Seed 25
- Seed 30
- Seed 35

To run all six configurations of two models and three seeds:
```bash
python3 ablation.py
```

To run a single configuration:
### Full-precision
```bash
python3 train_model.py --model full --epochs 10 --seed 25
python3 train_model.py --model full --epochs 10 --seed 30
python3 train_model.py --model full --epochs 10 --seed 35
```

### BNN
```bash
python3 train_model.py --model bnn --epochs 10 --seed 25
python3 train_model.py --model bnn --epochs 10 --seed 30
python3 train_model.py --model bnn --epochs 10 --seed 35
```


## Ablation: Full Precision vs. BNN

### Results table
| Model | Test Accuracy | Train Time (s) | Parameters | Seeds |
|---|---|---|---|---|
| Full precision | 97.90 ± 0.04 | 63.4 ± 2.1 | 204,042 | 25, 30, 35 |
| BNN (STE + clip) | 92.74 ± 0.36 | 70.7 ± 1.1 | 204,042 | 25, 30, 35 |
| **Paired gap (FP − BNN)** | **5.16 ± 0.48 pp** | — | — | — |

### Per-seed values
| Seed | Full precision | BNN | Paired gap (pp) |
|---|---|---|---|
| 25 | 97.95 | 92.23 | 5.72 |
| 30 | 97.86 | 92.95 | 4.91 |
| 35 | 97.89 | 93.04 | 4.85 |
| **Mean ± std** | **97.90 ± 0.04** | **92.74 ± 0.36** | **5.16 ± 0.48** |

### Discussion
When we compare our baseline model to BNN, the full-precision baseline model reaches a mean test accuracy of 97.90 ± 0.04% compared to 92.74 ± 0.36% for the BNN model, resulting in a mean paired gap of 5.16 ± 0.48 percentage points (pp). This 5.16 pp gap is larger than the seed-to-seed standard deviation (seeds 25, 30, 35) within either model, which is observed as 0.04 pp for full-precision and 0.36 pp for BNN. Our BNN's 7.26% error rate is also higher than the paper’s MNIST error rate of 1.0 - 1.4% for BNNs (Hubara et al.). The paper’s MLP uses three hidden layers of 4,096 units and 1,000 training epochs while ours uses one 256-unit hidden layer and 10 epochs. This error rate discrepancy can be attributed to training differences, such as using fewer hidden units and training for only 10 epochs. This shows that BNNs can still learn effectively, but the paper’s claim about the accuracy gap does not hold at a smaller scale.

<p align="center">
  <img src="results/seed_25_learning_curves.png" alt="Learning Curves (Seed 25)" width="500">
</p>
The BNN's epoch-to-epoch learning curve exhibits fluctuations compared to the smooth convergence of the full-precision baseline. While the full-precision model steadily increases from 96.48% in epoch 1 to 97.95% by epoch 10, the BNN curve increases abruptly at epoch 5 before gradually reaching 92.23%. This behavior can be explained by how binarized weights and activations are restricted to discrete +1 and -1 values, causing test accuracy to be unsteady when there are small updates to the weights and sign flips. Additionally, the Straight-Through Estimator (STE) approximates gradients during optimization. 

## Efficiency Profile

### Results table
The table includes the type of hardware, input/batch size, and measurement tools used for this experiment.

| Measurement | Description |
| :--- | :--- |
| Computer | MacBook Pro |
| Operating system | macOS |
| Processing device | CPU |
| Framework | PyTorch |
| Memory measurement library | psutil |
| Timing library | Python time |
| CPU measurement | Python process CPU time and wall time |
| Batch size | 100 |
| Dataset | MNIST |
| Epochs | 10 |

### Memory and CPU Measurements
These measurements are from a single run using seed 25.

| Metric | Full-precision | BNN |
| :--- | :--- | :--- |
| Memory (between epochs) | 355.01 MB | 356.18 MB |
| Average CPU Utilization | 47.75% | 48.73% |
| Trainable Parameters | 204,042 | 204,042 |

All efficiency measurements were collected on a MacBook Pro using Python's time and psutil modules on MNIST inputs (28×28, batch size 100) with no warm-up runs. The training times are averaged over three runs (seeds 25, 30, 35). In the table, the memory values reflect the amount of memory usage at the end of each epoch rather than the process's true peak memory. Since macOS has multi-core usage, the average CPU utilization value is normalized by the total number of CPU cores on the machine.

### Discussion
For both full-precision and BNN, the memory is almost identical, at 355.01 MB for full-precision and 356.18 MB for BNN, since BNN still stores full-precision weights for gradient updates. On CPU, BNN is approximately 11% slower than the full-precision baseline. The paper's speedup was measured on custom XNOR bitwise kernels, but PyTorch CPU execution performs floating-point matrix multiplications on binarized values. This hardware limitation demonstrates that using BNN without specialized kernels on a standard CPU can result in lower accuracy and slower speed.



## Reference
Hubara, I., Courbariaux, M., Soudry, D., El-Yaniv, R., & Bengio, Y. (2016). "Binarized Neural Networks." *Advances in Neural Information Processing Systems*, 29, 4107–4115.