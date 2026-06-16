# MNIST Activation Benchmark 🧠📈

![MNIST Benchmark](comparison_plot.png)

A comprehensive Jupyter Notebook experiment that benchmarks the performance of different neural network activation functions (ReLU, Sigmoid, Tanh) on the classic MNIST dataset using TensorFlow and Keras.

## 🎯 Project Overview

This project explores how different architectural and hyperparameter choices impact the learning dynamics of a single-hidden-layer neural network. Understanding activation functions is critical for designing efficient deep learning architectures. This notebook provides an empirical foundation by systematically comparing:

- **Activation Functions:** 
  - `ReLU` (Rectified Linear Unit) - The modern default for hidden layers, known for mitigating the vanishing gradient problem.
  - `Sigmoid` - A classic S-shaped function mapping inputs to `(0, 1)`, useful for probabilities but prone to vanishing gradients in deep networks.
  - `Tanh` (Hyperbolic Tangent) - Maps inputs to `(-1, 1)`, zero-centered, generally preferred over Sigmoid but still susceptible to saturation.
- **Hidden Layer Sizes:** `32`, `64`, `128`, and `256` neurons. We investigate how model capacity impacts learning and final accuracy.
- **Training Epochs:** Ranging from `5` to `10` epochs to observe both early convergence behavior and the onset of potential overfitting.

By systematically sweeping through these configurations, the notebook generates rich visualizations to compare training convergence, validation loss, and final validation accuracy.

## ✨ Features

- **Automated Experimentation Loop:** Seamlessly trains models across 12 different configurations (3 activations × 4 layer sizes).
- **Data Preprocessing:** Implements robust scaling of MNIST pixel values from `[0, 255]` to `[0, 1]` for stable gradient flow and faster convergence.
- **Rich Visualizations (Matplotlib):**
  - **Sample Viewer:** Displays MNIST samples using varied colormaps (`inferno`, `viridis`) to verify correct dataset loading and preprocessing.
  - **Loss Curves:** Compares training vs. validation loss across epochs, providing insights into model learning dynamics.
  - **Accuracy Comparison:** Visual representations showing final validation accuracy for every configuration.
  - **Saved Visualizations:** Automatically exports plots such as `comparison_plot.png` for easy sharing and inclusion in reports.
- **Dark Mode Aesthetics:** All plots are rendered with a sleek, custom dark theme for premium readability and a modern aesthetic.

## 🛠️ Prerequisites & Setup

### Requirements

Ensure you have Python 3.8 - 3.11 installed (Note: TensorFlow may not yet support Python 3.12/3.13+ on all platforms).

Install the required dependencies using the provided `requirements.txt` file:

```bash
pip install -r requirements.txt
```

**Dependencies include:**
- `tensorflow` - Core framework for building and training the neural networks.
- `numpy` - For numerical operations and data manipulation.
- `matplotlib` - For generating the loss curves and other visualizations.
- `jupyter` / `notebook` - To run the `.ipynb` experiment file.

### Running the Notebook

1. Clone this repository:
   ```bash
   git clone https://github.com/MuhammadAnas4774/MNIST-Activation-Benchmark.git
   cd MNIST-Activation-Benchmark
   ```
2. Start Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
3. Open `mnist_activation_comparison.ipynb` in your browser.
4. Run all cells sequentially to reproduce the benchmark and generate the plots.

## 📊 Detailed Findings

From running the benchmark, several key architectural insights emerge:

1. **ReLU Dominance:** `ReLU` generally achieves the fastest convergence and highest final accuracy. It does not suffer from saturation in the positive domain, allowing gradients to flow efficiently even in earlier layers.
2. **Sigmoid Limitations:** `Sigmoid` tends to suffer from slower convergence. Its outputs saturate near 0 or 1, causing the derivative to approach zero (the vanishing gradient problem). This makes weight updates extremely small, stalling the learning process.
3. **Tanh Middle-Ground:** `Tanh` provides a solid middle-ground. Being zero-centered helps the optimization process, allowing it to outperform Sigmoid, but it still slightly trails ReLU in overall convergence speed.
4. **Capacity vs. Performance:** Increasing the **neuron count** (from 32 to 256) steadily improves the model's ability to represent complex patterns, leading to higher accuracy. However, diminishing returns are observed beyond 128 neurons for this specific dataset, and larger layers increase the risk of overfitting if trained for too many epochs.

## 🧠 What is MNIST?

The MNIST (Modified National Institute of Standards and Technology) dataset is a large database of handwritten digits that is commonly used for training various image processing systems. It contains 60,000 training images and 10,000 testing images. Each image is a 28x28 grayscale square (784 pixels total). This project uses it as a standardized baseline to compare the fundamental learning characteristics of different neural architectures.

## 🤝 Contributing

Contributions are highly encouraged! If you'd like to improve the benchmark, here are some ideas:
- Add more modern activation functions (e.g., `Leaky ReLU`, `ELU`, `Swish`, `GELU`).
- Test deeper networks (2+ hidden layers).
- Experiment with different optimizers (`Adam`, `RMSprop`, `SGD` with momentum) or learning rate schedules.
- Add confusion matrices to see which digits each activation function struggles with the most.

To contribute, please fork the repository, create a feature branch, and submit a pull request!

## 📜 License

This project is open-source and available under the MIT License. Feel free to use, modify, and distribute it as you see fit.
