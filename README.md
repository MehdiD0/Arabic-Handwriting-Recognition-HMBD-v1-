# Arabic Handwriting Recognition (HMBD v1)

A Deep Learning system designed to recognize Arabic handwritten characters and digits across 115 categories. This model handles the complexity of Arabic script, distinguishing between characters in their **Isolated, Beginning, Middle, and End** positions.

## 🚀 Performance Overview
- **Accuracy:** 93.55%
- **Macro F1-Score:** 93.52%
- **Model Architecture:** EfficientNet_V2_S
- **Dataset Size:** 54,115 images

## 📊 Detailed Metrics

While the overall accuracy is high, we utilize Macro-averaging to ensure the model performs reliably across all 115 distinct forms, regardless of how many samples each class contains.

| Metric | Value | Description |
| :--- | :--- | :--- |
| **Accuracy** | 93.55% | Overall percentage of correct predictions |
| **Macro Precision** | 0.9365 | Average purity of predictions across all classes |
| **Macro Recall** | 0.9353 | Average ability to find all samples of a class |
| **Macro F1-Score** | 0.9352 | The harmonic mean of Precision and Recall |
| **Weighted F1-Score** | 0.9356 | F1-Score balanced by the number of samples per class |

### 🏆 Class-Level Analysis

#### **Top Performing Classes (F1-Score: 0.99 - 1.00)**
The model achieves near-perfect recognition for characters with unique structural features:
1. **Waw_Hamza_Isolated** (1.00): Highly unique shape with the Hamza flourish.
2. **Six / Eight / Nine**: Arabic digits often have more consistent structures than connected letters.
3. **Ha_Start**: Features a distinct loop that is easily identified by the CNN.

#### **Challenging Classes (Lowest F1-Scores)**
The lower scores in these classes reveal the "Visual Ambiguity" inherent in isolated character recognition:
1. **Five (0.59) & Ha_Isolated (0.62)**: These often appear as simple circles or teardrop shapes, leading to confusion with the Arabic digit **Zero**.
2. **Alf_Isolated (0.60) & One (0.64)**: Both are essentially vertical lines (ا vs ١). Without the context of a word or sentence, they are mathematically difficult to distinguish.
3. **Non_Middle (0.80)**: Frequently confused with other middle-form characters that feature a single dot above the stroke.

## 📉 Confusion Matrix Visualization
Due to the large number of classes (115), the matrix below is divided into 5x5 blocks for better readability.

<p align="center">
  <img src="arabic_conf_mat_grid.png" width="900">
  <br>
  <em>Grid lines are drawn every 5 classes to guide the eye across the 115-class heatmap.</em>
</p>

## 📂 Project Structure
```text
├── Models/                 # Trained model weights (.pth)
├── Notebooks/              # Training and Evaluation history (.ipynb)
├── Tests/                  # Sample images for local testing
├── arabic_classes.npy      # NumPy class mapping (115 labels)
├── arabic_conf_mat_grid.png # High-resolution result visualization
├── classes.txt             # Plain text class list
├── inference.py            # Local prediction script
└── README.md
```

## 💻 Usage

### Installation
```bash
pip install torch torchvision numpy Pillow
```

### Running Inference
```bash
# Test the model on a handwritten sample from the Tests folder
python inference.py Tests/image.png
```

## 📖 Dataset Information: HMBD v1
This project utilizes the **HMBD v1 (Handwritten Maghrebian-Based Dataset)**. 

*   **Total Images:** 54,115
*   **Classes:** 115 (Letters in all positions + digits)
*   **Volunteers:** 125
*   **Citation:** 
    > Balaha, H.M., Ali, H.A., Saraya, M. et al. A new Arabic handwritten character recognition deep learning system (AHCR-DLS). Neural Comput & Applic 33, 6325–6367 (2021). https://doi.org/10.1007/s00521-020-05397-2

### Citation BibTeX
```bibtex
@article{balaha2021new,
  title={A new Arabic handwritten character recognition deep learning system (AHCR-DLS)},
  author={Balaha, Hossam Magdy and Ali, Hesham Arafat and Saraya, Mohamed and Badawy, Mahmoud},
  journal={Neural Computing and Applications},
  volume={33},
  number={11},
  pages={6325--6367},
  year={2021},
  publisher={Springer}
}
```

## 📜 License
The dataset and this project are provided under the **CC BY-NC-SA 4.0** license.
- **Attribution:** Give appropriate credit.
- **Non-Commercial:** Do not use for commercial purposes.
- **Share Alike:** Distribute contributions under the same license.

***
*Developed using PyTorch and EfficientNet_V2_S.*