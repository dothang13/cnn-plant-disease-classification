# 🌿 CNN Plant Disease Classification – Đồ Án Cuối Kỳ Học Máy

**Đề tài:** Nghiên cứu và so sánh hiệu quả của các kiến trúc mạng CNN trong bài toán nhận diện và phân loại bệnh trên lá cây (Training from Scratch).

## MobileNetV2 — Nguyễn Văn An

MobileNetV2 được cài đặt bằng PyTorch và huấn luyện từ đầu trên bộ PlantVillage rút gọn. Sau 20 epoch, mô hình phân loại đúng **1.100/1.103 ảnh** trên tập test, đạt **99,73% accuracy**.

### Kết quả thực nghiệm

| Chỉ số | Kết quả |
| :--- | ---: |
| Accuracy trên tập test | **99,73%** |
| Precision (macro) | 99,55% |
| Recall (macro) | 99,79% |
| F1-score (macro) | 99,67% |
| Accuracy cao nhất trên tập validation | 100,00% |
| Thời gian huấn luyện | 11,16 phút |
| Thời gian suy luận trung bình | 1,1327 ms/ảnh |
| Số tham số | 2.232.839 |
| Dung lượng tệp trọng số | 8,755 MiB |

Các số liệu trên lấy từ lần thực nghiệm đã lưu trên nhánh này. Ma trận nhầm lẫn dùng cùng thứ tự với ánh xạ 7 lớp của nhóm. [Báo cáo chi tiết (JSON)](outputs/mobilenetv2/mobilenetv2_evaluation_results.json) · [Bảng tổng hợp (CSV)](outputs/mobilenetv2/mobilenetv2_evaluation_summary.csv)

![Biểu đồ loss và accuracy của MobileNetV2 trong 20 epoch](outputs/mobilenetv2/mobilenetv2_training_curves.png)

![Ma trận nhầm lẫn 7 lớp của MobileNetV2 trên tập test](outputs/mobilenetv2/mobilenetv2_confusion_matrix.png)

### Kiến trúc và dữ liệu

MobileNetV2 dùng các khối *inverted residual* với tích chập theo từng kênh (*depthwise convolution*) và phép chiếu tuyến tính ở cuối khối (*linear bottleneck*). Bản cài đặt nhận ảnh RGB kích thước `224 × 224`, lấy trung bình đặc trưng theo không gian (*global average pooling*) và trả về 7 logits. [Mã mô hình](code/mobilenetv2.py) · [Bài báo MobileNetV2, Sandler và cộng sự (CVPR 2018)](https://research.google/pubs/inverted-residuals-and-linear-bottlenecks-mobile-networks-for-classification-detection-and-segmentation/)

Bộ dữ liệu có 7.358 ảnh thuộc 7 lớp của táo, ngô, nho và dâu tây. Nhóm chia cố định 5.151 ảnh train, 1.104 ảnh validation và 1.103 ảnh test. Pipeline chỉ áp dụng tăng cường dữ liệu cho tập train. [Ánh xạ nhãn và danh sách ảnh](datasets/) · [Mã tiền xử lý](code/preprocessing.py)

### Chạy trên máy local

Cần Python 3.10 trở lên. Lấy mã từ nhánh `MobileNetV2` bằng Git.

```bash
git clone --branch MobileNetV2 https://github.com/dothang13/cnn-plant-disease-classification.git
cd cnn-plant-disease-classification
```

Đặt ảnh của nhóm vào `datasets/train/`, `datasets/valid/` và `datasets/test/` theo đường dẫn trong các tệp danh sách của repo.

```bash
python -m pip install -r requirements.txt
python code/mobilenetv2.py
python code/train_mobilenetv2.py --epochs 20 --batch-size 32 --lr 0.001 --scheduler plateau --output-dir outputs/mobilenetv2_rerun
python code/evaluate_mobilenetv2.py --output-dir outputs/mobilenetv2_rerun
```

Script huấn luyện dùng seed 42, CrossEntropyLoss, Adam với weight decay `1e-4` và ReduceLROnPlateau theo validation loss. Trọng số `mobilenetv2_best.pth` được chọn theo accuracy cao nhất trên tập validation. Script đánh giá nạp tệp này để đo các chỉ số trên tập test. Các lệnh trên ghi kết quả lần chạy mới vào `outputs/mobilenetv2_rerun/`. [Script huấn luyện](code/train_mobilenetv2.py) · [Script đánh giá](code/evaluate_mobilenetv2.py)

### Chạy trên Google Colab

Mở notebook bằng Google Colab, bật GPU, rồi đặt `DRIVE_DATA_ROOT` trỏ tới thư mục Google Drive chứa `train/`, `valid/` và `test/`. Đặt `DRIVE_OUTPUT_DIR` tới nơi lưu trọng số, lịch sử huấn luyện và báo cáo đánh giá, sau đó chạy các ô từ trên xuống. [Notebook MobileNetV2](notebooks/MobileNetV2_PlantDisease_Experiment.ipynb)

---

## 👥 Phân Công Nhóm (4 Thành Viên)

| Thành Viên | Vai Trò | Kiến Trúc CNN Phụ Trách | File Mô Hình | Trọng Số Bàn Giao |
| :--- | :--- | :--- | :--- | :--- |
| **Võ Thành Nhân** | Trưởng nhóm | **AlexNet** (from scratch) | `code/alexnet.py` | `alexnet_best.pth` |
| **Nguyễn Đỗ Thắng** | Thành viên | **VGG16-BN** (from scratch) | `code/vgg16_bn.py` | `vgg16bn_best.pth` |
| **Đặng Quang Sơn** | Thành viên | **ResNet18** (from scratch) | `code/resnet18.py` | `resnet18_best.pth` |
| **Nguyễn Văn An** | Thành viên | **MobileNetV2** (from scratch) | `code/mobilenetv2.py` | `mobilenetv2_best.pth` |

---

## 📂 Cấu Trúc Thư Mục Dự Án (Clean & Chuẩn Hóa)

```text
CuoiKy/
├── code/                                      # Source code chính của dự án
│   ├── preprocessing.py                       # [Chung] Pipeline tiền xử lý & DataLoader (Võ Thành Nhân)
│   ├── vgg16_bn.py                            # [Đỗ Thắng - T06] Kiến trúc VGG16-BN cài đặt từ đầu (from scratch)
│   ├── train_vgg16_bn.py                      # [Đỗ Thắng - T09..T12] Script huấn luyện 20 epochs, lưu checkpoint & best model
│   └── evaluate_vgg16_bn.py                   # [Đỗ Thắng - T13] Script đánh giá 9 tiêu chí trên tập Test & vẽ Confusion Matrix
│
├── notebooks/                                 # Jupyter Notebooks chạy trên Google Colab / Local
│   └── VGG16_BN_PlantDisease_Experiment.ipynb # [Đỗ Thắng] Notebook thực nghiệm hoàn chỉnh (T06 -> T13)
│
├── datasets/                                  # Bộ dữ liệu PlantVillage rút gọn (7 lớp, 7,358 ảnh)
│   ├── train/                                 # Tập huấn luyện (5,151 ảnh - 70%)
│   ├── valid/                                 # Tập kiểm định (1,104 ảnh - 15%)
│   ├── test/                                  # Tập kiểm tra (1,103 ảnh - 15%)
│   ├── label_mapping.json                     # Ánh xạ 7 lớp bệnh chuẩn hóa
│   ├── train_list.txt                         # Danh sách đường dẫn ảnh tập Train (seed=42)
│   ├── valid_list.txt                         # Danh sách đường dẫn ảnh tập Valid (seed=42)
│   └── test_list.txt                          # Danh sách đường dẫn ảnh tập Test  (seed=42)
│
├── outputs/                                   # Thư mục lưu kết quả thực nghiệm để bàn giao
│   └── vgg16_bn/                              # Sản phẩm bàn giao (Deliverables) của Nguyễn Đỗ Thắng
│       ├── checkpoints/                       # Lưu checkpoint mỗi 5 epochs (T10)
│       ├── vgg16bn_best.pth                   # Trọng số mô hình tốt nhất theo val_acc (T12)
│       ├── vgg16bn_training_history.json      # Lịch sử Loss/Acc & thời gian huấn luyện (T11, T12)
│       ├── vgg16bn_training_history.csv       # Bảng lịch sử theo từng epoch (T11)
│       ├── vgg16bn_training_curves.png        # Biểu đồ Train vs Val Loss/Accuracy (T11)
│       ├── vgg16bn_evaluation_results.json    # Đầy đủ 9 chỉ số đánh giá trên tập Test (T13)
│       ├── vgg16bn_evaluation_summary.csv     # Bảng tóm tắt gửi Trưởng nhóm tổng hợp (T13, T14)
│       └── vgg16bn_confusion_matrix.png       # Ma trận nhầm lẫn 7x7 trên tập Test (T13)
│
├── docs/                                      # Tài liệu kế hoạch & báo cáo
│   ├── TimeLine - Machine Learning Project.xlsx
│   └── VGG16_BN_Theory_Report_Notes.md        # Nội dung lý thuyết VGG16-BN phục vụ viết báo cáo & làm slide (T16)
│
├── requirements.txt                           # Danh sách thư viện Python cần thiết
└── README.md                                  # Hướng dẫn cài đặt và chạy thực nghiệm
```

---

## ⚙️ Cài Đặt Môi Trường

Yêu cầu: **Python >= 3.10**, **PyTorch >= 2.0**.

```bash
pip install -r requirements.txt
```

---

## 🚀 Hướng Dẫn Chạy Phần Code Của Nguyễn Đỗ Thắng (`VGG16-BN`)

### 1. Kiểm tra kiến trúc & số lượng tham số (Deliverable T06)
```bash
python code/vgg16_bn.py
```
- Kiểm tra forward pass với batch giả lập `(4, 3, 224, 224)` cho ra đúng kích thước `(4, 7)`.
- In tổng số tham số của VGG16-BN: **134,293,447 parameters (~134.29 M)**.

### 2. Kiểm tra pipeline tiền xử lý dữ liệu chung (Deliverable T04)
```bash
python code/preprocessing.py
```

### 3. Huấn luyện mô hình VGG16-BN từ đầu (Deliverables T09, T10, T11, T12)
```bash
python code/train_vgg16_bn.py --epochs 20 --batch-size 32 --lr 0.0001 --scheduler plateau
```
*(Khuyến nghị `--lr 0.0001` cho VGG16-BN theo đúng quy ước hội tụ trong Common Experiment Config; nếu chạy trên GPU ít VRAM bị báo OOM, có thể giảm `--batch-size 16`).*

### 4. Đánh giá mô hình trên tập Test (Deliverable T13)
```bash
python code/evaluate_vgg16_bn.py
```
Script sẽ tự động nạp `outputs/vgg16_bn/vgg16bn_best.pth`, chạy trên `test_list.txt` (1,103 ảnh) và xuất ra:
- `vgg16bn_confusion_matrix.png`
- `vgg16bn_evaluation_results.json`
- `vgg16bn_evaluation_summary.csv`

---

## 📊 Kết Quả Thực Nghiệm VGG16-BN (Nguyễn Đỗ Thắng)

| Cấu hình Learning Rate | Test Accuracy | Macro Precision | Macro Recall | Macro F1-score | Training Time | Inference Time | Model Size | Parameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lr = 1e-3` (Baseline) | 82.86% | 0.6418 | 0.6810 | 0.6532 | 34.19 phút | 5.826 ms/ảnh | 512.35 MB | 134.29 M |
| **`lr = 1e-4` (Chính thức)** | **99.46%** | **0.9918** | **0.9939** | **0.9928** | **35.31 phút** | **5.099 ms/ảnh** | **512.35 MB** | **134.29 M** |

![VGG16-BN Training Curves](outputs/vgg16_bn/vgg16bn_training_curves.png)
![VGG16-BN Confusion Matrix](outputs/vgg16_bn/vgg16bn_confusion_matrix.png)
