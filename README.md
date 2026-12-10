# 🌿 CNN Plant Disease Classification – Đồ Án Cuối Kỳ Học Máy

**Đề tài:** Nghiên cứu và so sánh hiệu quả của 4 kiến trúc mạng CNN (**AlexNet**, **VGG16-BN**, **ResNet-18**, **MobileNetV2**) trong bài toán nhận diện và phân loại bệnh trên lá cây (Training from Scratch) trên tập dữ liệu PlantVillage rút gọn (7 lớp, 7.358 ảnh), kèm ứng dụng web demo bằng **Streamlit**.

---

## 👥 Phân Công Nhóm & Cấu Trúc Nhánh Git

| Thành Viên | Vai Trò | Kiến Trúc CNN | Nhánh Tính Năng | File Mô Hình | Trọng Số Bàn Giao |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Võ Thành Nhân** | Trưởng nhóm | **AlexNet** (from scratch) | `feat/alexnet` | `code/alexnet.py` | `alexnet_best.pth` |
| **Nguyễn Đỗ Thắng** | Thành viên | **VGG16-BN** (from scratch) | `feat/VGG-BN` | `code/vgg16_bn.py` | `vgg16bn_best.pth` |
| **Đặng Quang Sơn** | Thành viên | **ResNet-18** (from scratch) | `feat/resnet18` | `code/resnet18.py` | `resnet18_best.pth` |
| **Nguyễn Văn An** | Thành viên | **MobileNetV2** (from scratch) | `feat/MobileNetV2` | `code/mobilenetv2.py` | `mobilenetv2_best.pth` |

Nhánh **`main`** tổng hợp đầy đủ mã nguồn, notebook, kết quả đánh giá của cả **4 mô hình** và ứng dụng **Streamlit** (`program/`).

---

## 📊 Tổng Hợp Kết Quả Thực Nghiệm (Tập Test: 1.103 ảnh, 7 lớp)

| Mô hình | Test Accuracy | Macro Precision | Macro Recall | Macro F1-score | Training Time | Inference Time | Model Size | Parameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** | **99.82%** | 0.9977 | 0.9977 | 0.9977 | 9.22 phút | 0.834 ms/ảnh | 42.73 MB | 11.18 M |
| **MobileNetV2** | **99.73%** | 0.9955 | 0.9979 | 0.9967 | 11.16 phút | 1.133 ms/ảnh | 8.76 MB | 2.23 M |
| **VGG16-BN** (`lr=1e-4`) | **99.46%** | 0.9918 | 0.9939 | 0.9928 | 35.31 phút | 5.099 ms/ảnh | 512.35 MB | 134.29 M |
| **AlexNet** | *(xem notebook)* | — | — | — | — | — | — | — |

---

## 🚀 Chạy Ứng Dụng Web Demo (Streamlit)

### 1. Cài đặt thư viện
Yêu cầu **Python >= 3.10**.

```bash
pip install -r requirements.txt
```

### 2. Đặt file trọng số `.pth`
Do các file trọng số có dung lượng lớn nên không lưu trực tiếp trên GitHub. Tải các file trọng số từ Google Drive của nhóm và đặt vào **1 trong 2 vị trí** (ứng dụng sẽ tự động tìm kiếm):

| Mô hình | Đường dẫn ưu tiên (`program/model/`) | Hoặc đường dẫn fallback (`outputs/`) |
| :--- | :--- | :--- |
| **AlexNet** | `program/model/alexnet/alexnet_best.pth` | `outputs/alexnet/alexnet_best.pth` |
| **ResNet-18** | `program/model/resnet18/resnet18_best.pth` | `outputs/resnet18/resnet18_best.pth` |
| **VGG16-BN** | `program/model/vgg16_bn/vgg16bn_best.pth` | `outputs/vgg16_bn/vgg16bn_best.pth` |
| **MobileNetV2** | `program/model/mobilenet/mobilenetv2_best.pth` | `outputs/mobilenetv2/mobilenetv2_best.pth` |

### 3. Khởi chạy Streamlit

```bash
streamlit run program/app.py
```

---

## 📂 Cấu Trúc Thư Mục Dự Án (`main`)

```text
CuoiKy/
├── code/                                        # Mã nguồn kiến trúc, huấn luyện và đánh giá
│   ├── preprocessing.py                         # Pipeline tiền xử lý & DataLoader dùng chung
│   ├── alexnet.py                               # Kiến trúc AlexNet
│   ├── vgg16_bn.py / train_vgg16_bn.py / evaluate_vgg16_bn.py
│   ├── resnet18.py / train_resnet18.py / evaluate_resnet18.py
│   └── mobilenetv2.py / train_mobilenetv2.py / evaluate_mobilenetv2.py
│
├── program/                                     # Ứng dụng web demo Streamlit (4 mô hình)
│   ├── .streamlit/config.toml                   # Cấu hình giao diện Streamlit
│   ├── app.py                                   # Giao diện chính Streamlit
│   ├── config.py                                # Cấu hình 4 mô hình và đường dẫn trọng số
│   ├── models_loader.py                         # Khởi tạo kiến trúc & nạp checkpoint
│   ├── inference.py                             # Tiền xử lý ảnh & dự đoán 7 lớp
│   ├── ui_styles.py                             # CSS tùy chỉnh giao diện
│   └── requirements.txt                         # Thư viện tối thiểu để chạy web app
│
├── notebooks/                                   # Jupyter Notebooks thực nghiệm (Colab / Local)
│   ├── train_alexnet_colab.ipynb
│   ├── VGG16_BN_PlantDisease_Experiment.ipynb
│   ├── Train_Eval_ResNet18_Colab.ipynb
│   └── MobileNetV2_PlantDisease_Experiment.ipynb
│
├── datasets/                                    # Cấu hình dữ liệu PlantVillage rút gọn (7 lớp)
│   ├── label_mapping.json                       # Ánh xạ 7 lớp bệnh chuẩn hóa
│   ├── train_list.txt                           # 5.151 ảnh train (70%, seed=42)
│   ├── valid_list.txt                           # 1.104 ảnh valid (15%, seed=42)
│   └── test_list.txt                            # 1.103 ảnh test  (15%, seed=42)
│
├── outputs/                                     # Kết quả đánh giá, biểu đồ & lịch sử huấn luyện
│   ├── vgg16_bn/
│   ├── resnet18/
│   └── mobilenetv2/
│
├── requirements.txt                             # Thư viện đầy đủ (Training + Streamlit)
└── README.md
```
