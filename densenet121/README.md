# DenseNet121 — Phân Loại Bệnh Lá Đậu (iBean)

Thư mục này hoàn toàn **độc lập (standalone)**, hỗ trợ chạy **DenseNet121** theo 2 cách:

## 1. Chạy dưới dạng Console (CLI)

Cài đặt thư viện (nếu chạy trên máy cục bộ chưa có PyTorch):
```bash
pip install -r densenet121/requirements.txt
```

Chạy huấn luyện từ đầu (**From Scratch**, mặc định theo `config.json` — 60 epochs, Early Stopping `patience=12`):
```bash
python densenet121/train.py
```

Các tùy chọn CLI hữu ích:
```bash
# Train từ đầu với số epoch tùy chỉnh và thư mục dữ liệu cục bộ
python densenet121/train.py --from-scratch --epochs 60 --batch-size 32 --data-dir ./ibean_data

# Train Transfer Learning 2 giai đoạn (Pretrained ImageNet)
python densenet121/train.py --pretrained --epochs 20

# Chỉ đánh giá lại checkpoint đã lưu và xuất biểu đồ + REPORT.md
python densenet121/train.py --eval-only
```

## 2. Chạy dưới dạng 1 file Jupyter Notebook duy nhất

Mở và chạy trực tiếp file [densenet121_ibean.ipynb](densenet121_ibean.ipynb) trên Google Colab hoặc JupyterLab — toàn bộ mã nguồn (tải dataset, augmentation, kiến trúc DenseNet121, huấn luyện, đánh giá Test, vẽ biểu đồ, xuất báo cáo) đều được gói gọn trong **1 file `.ipynb` duy nhất** và đã kèm sẵn kết quả chạy thực tế.

## Sản phẩm đầu ra
- `checkpoints/best_model_from_scratch.pt` (hoặc `best_model.pt` nếu `--pretrained`)
- `metrics/history.json`, `metrics/test_metrics.json`, `metrics/predictions.json`
- `figures/learning_curves.png`, `figures/confusion_matrix.png`, `figures/roc_curves.png`, `figures/misclassified_samples.png`
- `REPORT.md`
