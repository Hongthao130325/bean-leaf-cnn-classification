# Báo Cáo Phân Tích Mô Hình: DenseNet121 (From Scratch (weights=None))

## 1. Cấu Hình & Thông Số
- **Kiến trúc**: `torchvision.models.densenet121` (`pretrained = False`)
- **Tổng số tham số**: `6,956,931` (6.96M)
- **Checkpoint (`best_model_from_scratch.pt`)**: **27.13 MB**
- **Phần cứng**: `Tesla T4` | **Seed**: `42` | **Batch Size**: `32`

## 2. Quá Trình Huấn Luyện
- **Epochs đã chạy**: `47` | **Best Epoch**: `35` (`val_macro_f1 = 96.25%`, `val_loss = 0.2933`)
- **Thời gian huấn luyện**: **649.6s** (~10.83 phút)

![Learning Curves](figures/learning_curves.png)

## 3. Kết Quả Trên Tập Test (128 ảnh)

| Chỉ số | Giá trị |
| :--- | :---: |
| **Test Accuracy** | **92.19%** (118/128) |
| **Macro Precision / Recall / F1** | 92.66% / 92.16% / **92.23%** |
| **ROC-AUC (OvR Macro)** | **0.9914** |
| **GPU / CPU Latency (batch=1)** | 17.544 ms / 139.021 ms |

### Chi tiết từng lớp
| Lớp | Precision | Recall | F1-Score | ROC-AUC | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `angular_leaf_spot` | 91.30% | 97.67% | 94.38% | 0.9962 | 43 |
| `bean_rust` | 86.67% | 90.70% | 88.64% | 0.9792 | 43 |
| `healthy` | 100.00% | 88.10% | 93.67% | 0.9989 | 42 |

![Confusion Matrix](figures/confusion_matrix.png)
![ROC Curves](figures/roc_curves.png)

## 4. Phân Tích Lỗi Sai (10/128)
| STT | Tên file | Nhãn thật | Dự đoán | Độ tin cậy |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `bean_rust_0050.jpg` | `bean_rust` | `angular_leaf_spot` | 83.1% |
| 2 | `healthy_0115.jpg` | `healthy` | `bean_rust` | 78.1% |
| 3 | `healthy_0088.jpg` | `healthy` | `bean_rust` | 73.2% |
| 4 | `bean_rust_0073.jpg` | `bean_rust` | `angular_leaf_spot` | 72.1% |
| 5 | `bean_rust_0052.jpg` | `bean_rust` | `angular_leaf_spot` | 69.8% |
| 6 | `healthy_0120.jpg` | `healthy` | `bean_rust` | 68.1% |
| 7 | `angular_leaf_spot_0032.jpg` | `angular_leaf_spot` | `bean_rust` | 54.1% |
| 8 | `healthy_0121.jpg` | `healthy` | `bean_rust` | 53.4% |
| 9 | `healthy_0091.jpg` | `healthy` | `bean_rust` | 49.9% |
| 10 | `bean_rust_0068.jpg` | `bean_rust` | `angular_leaf_spot` | 49.9% |

![Misclassified Samples](figures/misclassified_samples.png)
