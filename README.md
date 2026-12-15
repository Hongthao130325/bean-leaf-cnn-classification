# bean-leaf-cnn-classification
Phân loại bệnh lá cây đậu (iBean) - VGG19-BN, ResNet50, MobileNetV2, DenseNet121 - From Scratch vs Pretrained
# Phân loại bệnh trên lá cây đậu (iBean) bằng CNN

Đồ án môn **Học Máy & Ứng Dụng** — Nhóm 4 thành viên.

## 1. Mục tiêu
Xây dựng và so sánh **4 kiến trúc CNN** theo 2 hướng — **tự cài đặt từ đầu (`From Scratch`)** và **Học chuyển giao + Tinh chỉnh 2 giai đoạn (`Pretrained + Fine-tuning 30%`)**, kèm thí nghiệm đối chứng tắt Data Augmentation (`noaug`), giải thích mô hình bằng **Grad-CAM (logits)** và **Phân tích lỗi**:

| Thành viên | Kiến trúc CNN | Key chuẩn | Mảng phụ trách chính |
|---|---|---|---|
| Trần Hồng Thảo  | **VGG19-BN** | `vgg19` | EDA, thiết lập Git/Drive, ghép Notebook tổng          |
| Phạm Phú Thạnh  | **ResNet50** | `resnet50` | Pipeline tiền xử lý & hàm train chung, review PR   |
| Nguyễn Thanh Hậu| **MobileNetV2** | `mobilenetv2` | Đánh giá 8 chỉ số, 3 bảng so sánh & 5 biểu đồ|
| Nguyễn Văn Lợi  | **DenseNet121** | `densenet121` | Grad-CAM (logits), Phân tích lỗi & Cell Demo |

## 2. Bộ dữ liệu
- **iBean** (*AI-Lab-Makerere / NaCRRI*, 1.295 ảnh chụp thực địa, 3 lớp: `angular_leaf_spot`, `bean_rust`, `healthy`):
  - Nguồn Hugging Face: https://huggingface.co/datasets/AI-Lab-Makerere/beans
  - Repo tham khảo gốc: https://github.com/trizkynoviandy/bean-leaf-classification

## 3. Cấu trúc thư mục
```text
bean-leaf-cnn-classification/
├── member_notebooks/          # 8 notebook làm việc riêng của 4 thành viên (00 → 07)
├── history/                   # 10 file log .csv & 10 file metadata .json
├── outputs/                   # label_mapping.json, 3 bảng .csv & các biểu đồ .png
├── Bean_Leaf_CNN_Final.ipynb  # File notebook tổng hợp duy nhất để nộp (tạo ở bước cuối)
├── .gitignore
└── README.md
```

## 4. Quy ước lưu trữ
- **GitHub (repo này):** toàn bộ `.ipynb`, `history/*.csv`, `history/*.json`, `outputs/*.csv`, `outputs/*.png`, `README.md`, `.gitignore`.
- **Google Drive (`HocMayVaUngDung_Final/`):** `datasets/` và 14 file trọng số `models/*.keras` *(không push lên GitHub vì vượt giới hạn 100 MB)*.
  - Link Google Drive chung: https://drive.google.com/drive/folders/1XvYyUNJ5NYUSlLpX4TBuARHANOIyPHTd
