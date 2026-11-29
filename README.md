# 📦 MobileNet-v2 Quantization Assignment  

---
## 📚 Background  
This repository contains the basic code to perform **Quantization** on the **MobilenetV2** architecture trained on the **CIFAR-10** dataset.  
**quantization bits** of both the **weights** and **activations** are cross combined for 8 combinations, and model performance **before** and **after** quantization is evaluated. 
---

## ▶️ Example Usage  

To perform **n-bit Quantization**, run:  

```bash
for w in 2 4 8; do
 for a in 2 4 8; do
   python test.py --weight_quant_bits $w --activation_quant_bits $a
 done
done
```
📝 Assignment Tasks

✅ Task 1: Train MobileNet-v2

  - Train MobileNet-v2 on the CIFAR-10 / CIFAR-100 dataset.
  - python main.py
  
✅ Task 2: Custom Quantization Implementation

  - Write your own custom quantization code to compress the model.

✅ Task 3: Quantization Analysis Report

  - Provide a detailed summary including:
    
    - a. Compression ratio of the weights
    
    - b. Compression ratio of the activations
    
    - c. Final approximated model size (in MB) after quantization
    
    - d. Upload the complete code to your GitHub repository and share the link on Moodle

⚠️ Important Notes

  - Accuracy matters in quantization.
  
  - 🏆 The submission with the best compression ratio (while maintaining accuracy) will receive the maximum points.
  
  - 📤 Submission Requirements
  
    - Complete implementation of MobileNet-v2 training and quantization
    
    - Detailed analysis report with all required metrics (a–d above)
    
    - Upload the full code to your GitHub repository
    
    - Submit the GitHub repository link on Moodle

📊 Evaluation Criteria

  - Functionality: Working implementation of training + quantization
  
  - Compression Performance: Higher compression ratios score more points
  
  - Accuracy Retention: Maintain performance after quantization
  
  - Code Quality: Clean, well-documented, and organized code
  
  - Analysis: Comprehensive reporting of quantization metrics
