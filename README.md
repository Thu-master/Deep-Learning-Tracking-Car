# 🚗 Deep Learning — Phát Hiện & Đếm Phương Tiện Giao Thông (UA-DETRAC)

[![Framework](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Model](https://img.shields.io/badge/Model-YOLOv8%20%7C%20Faster%20R--CNN-00FFFF)](https://github.com/ultralytics/ultralytics)
[![Demo](https://img.shields.io/badge/Demo-Gradio%20%2B%20ByteTrack-FF7C00)](https://www.gradio.app/)
[![Dataset](https://img.shields.io/badge/Dataset-UA--DETRAC-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/bratjay/ua-detrac-orig)

Đề án môn học **Deep Learning**: xây dựng quy trình hoàn chỉnh (End-to-End) để **phát hiện và đếm số lượng phương tiện giao thông** theo từng loại trên ảnh tĩnh và video từ tập dữ liệu **UA-DETRAC**, sử dụng **PyTorch**.

---

## 1. Mục tiêu & Quy trình thực hiện (Workflow)

1. **Khám phá dữ liệu (EDA)**: Phân tích 100 chuỗi video (60 Train / 40 Test), thống kê phân bố 4 lớp phương tiện (`car`, `bus`, `van`, `others`), 4 điều kiện thời tiết (`sunny`, `cloudy`, `rainy`, `night`), mật độ xe và vùng bỏ qua (`ignored_region`).
2. **Tiền xử lý & Làm sạch dữ liệu**:
   - **Chống Data Leakage**: Chia 60 chuỗi Train gốc thành **48 chuỗi Train / 12 chuỗi Val** phân tầng theo thời tiết; giữ nguyên **40 chuỗi Test** hoàn toàn độc lập.
   - **Adaptive Stride**: Lấy mẫu `stride = 15` cho chuỗi thường và `stride = 5` (dày gấp 3×) cho **26/48 chuỗi khó** (trời mưa `rainy` hoặc có nhiều lớp hiếm `others`/`bus`) → thu được **9.691 ảnh Train**, **1.047 ảnh Val**, **2.265 ảnh Test**.
   - **Xử lý `ignored_region`**: Tô màu xám chuẩn YOLO `(114, 114, 114)` lên các vùng không gán nhãn để tránh phạt False Positive oan.
   - **Chuẩn hóa nhãn**: Kẹp tọa độ trong khung hình, lọc box `< 2px`, chuyển đổi XML sang định dạng YOLO `[0, 1]`.
3. **Huấn luyện & Đối chứng mô hình (PyTorch)**:
   - So sánh **Baseline Zero-shot COCO** vs **YOLOv8n** vs **YOLOv8s (One-stage chính)** vs **Faster R-CNN ResNet50-FPN (Two-stage bằng `torchvision`)**.
4. **Tinh chỉnh (Fine-tuning & Ablation Study)**:
   - Nâng độ phân giải đầu vào `640 → 960` (`close_mosaic=3`, `mixup=0.1`) để cải thiện nhận diện xe nhỏ ở xa.
   - Quét lưới hậu xử lý `(Confidence, IoU)` trên tập Validation để tối ưu riêng cho **MAE đếm xe**.
5. **Đánh giá toàn diện (Detection + Counting)**:
   - `Precision`, `Recall`, `mAP@0.5`, `mAP@0.5:0.95`, `Confusion Matrix (5×5)`, `ROC & AUC (One-vs-Rest)`, `Training Curves`.
   - `MAE`, `RMSE`, `R²`, `Mean Class MAE`, phân tích theo điều kiện thời tiết và phân tích lỗi (Error Analysis).
6. **Triển khai Demo tương tác (Gradio Web UI)**:
   - **Tab Ảnh**: Hỗ trợ cả chế độ **UA-DETRAC Fine-tuned** (`car, bus, van, others`) và **COCO General Traffic** (`motorcycle, car, bus, truck` — kiểm thử thêm ảnh giao thông Việt Nam có xe máy).
   - **Tab Video**: Tích hợp theo vết đa đối tượng **ByteTrack** + vạch đếm (**Line Crossing**) để không đếm trùng phương tiện qua các frame.

---

## 2. Kết quả thực nghiệm trên tập Test độc lập (40 chuỗi video — 2.265 ảnh)

### 2.1 So sánh tổng quan các mô hình

| Mô hình | Độ phân giải | mAP@0.5 | mAP@0.5:0.95 | MAE tổng (↓) | Mean Class MAE (↓) | RMSE (↓) | R² (↑) | Tốc độ (FPS ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLOv8s (Zero-shot COCO) | 640 | — | — | 2.175 | 0.838 | 3.257 | 0.825 | 83.5 |
| YOLOv8n (Fine-tuned) | 640 | 0.588 | 0.411 | 2.183 | 0.722 | 3.373 | 0.812 | **112.2** |
| YOLOv8s (Fine-tuned 640) | 640 | **0.640** | 0.455 | 1.976 | 0.650 | 2.997 | 0.852 | 86.7 |
| **YOLOv8s (Tuned 960 + Opt Thresh)** | **960** | 0.635 | **0.458** | **1.928** | 0.666 | 3.016 | 0.850 | 56.5 |
| Faster R-CNN ResNet50-FPN *(Test subset)* | 960 | — | — | 1.782 | 0.635 | 2.580 | 0.889 | 5.4 |

> **Nhận xét nổi bật**:
> - Fine-tune giúp giảm ~**21% sai số phân loại từng lớp** (`Mean Class MAE`: `0.838 → 0.650–0.666`) so với Zero-shot COCO.
> - **Đánh đổi Chính xác vs Tốc độ**: Faster R-CNN (Two-stage) đạt MAE thấp nhất (`1.782`) nhưng chỉ chạy **5.4 FPS**, trong khi **YOLOv8s (One-stage)** nhanh gấp **10–16×** (**56.5–86.7 FPS**), đáp ứng tốt bài toán giám sát giao thông thời gian thực.

### 2.2 Kết quả chi tiết theo từng lớp & điều kiện thời tiết (`YOLOv8s 960 Tuned`)

| Lớp phương tiện | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | ROC-AUC | Test MAE (xe/ảnh) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`car`** | 0.908 | 0.813 | 0.870 | 0.636 | **0.952** | 1.699 |
| **`bus`** | 0.891 | 0.824 | 0.870 | 0.598 | **0.964** | 0.246 |
| **`van`** | 0.575 | 0.606 | 0.574 | 0.451 | 0.838 | 0.438 |
| **`others`** | 0.432 | 0.166 | 0.225 | 0.147 | 0.589 | 0.281 |
| **Macro-Average AUC** | — | — | — | — | **0.836** | — |

- **MAE theo điều kiện thời tiết**: `sunny`: **1.11** | `night`: **1.49** | `cloudy`: **2.01** | `rainy`: **3.24** (trời mưa và mật độ xe đông 12.03 xe/ảnh trên tập Test là thách thức lớn nhất).

---

## 3. Cấu trúc dự án

```text
├── project_detect_car.ipynb      # Notebook chính (EDA -> Tiền xử lý -> Train -> Eval -> ROC/AUC -> Demo)
├── app_demo.py                   # Ứng dụng Gradio chạy Demo độc lập (offline trên máy cá nhân)
├── SLIDE_AND_QA_GUIDE.md         # Dàn ý 14 Slide PowerPoint & 15 câu hỏi vấn đáp kèm đáp án
├── ua_detrac_deliverables.zip    # Gói kết quả đã xuất (toàn bộ biểu đồ PNG, CSV & best_detrac_yolov8s.pt)
├── yolov8n.pt / yolov8s.pt       # Trọng số pretrained COCO gốc (dùng cho Transfer Learning & chế độ COCO)
└── .gitignore                    # Bỏ qua tập dữ liệu thô & file nén dung lượng lớn (>1.8GB)
```

---

## 4. Hướng dẫn chạy nhanh

### Cách 1: Chạy toàn bộ quy trình trên Google Colab
1. Upload `project_detect_car.ipynb` lên [Google Colab](https://colab.research.google.com/).
2. Chọn **Runtime → Change runtime type → T4 GPU**.
3. Chạy từ trên xuống dưới (dữ liệu `bratjay/ua-detrac-orig` được tải tự động qua `kagglehub`).

### Cách 2: Chạy nhanh Demo trên Colab sau khi bị disconnect
- Mở `project_detect_car.ipynb` → kéo xuống **Phần 7 (Cell 7.1 — Standalone Demo)** và chỉ chạy duy nhất cell đó.
- Chọn file `best_detrac_yolov8s.pt` (giải nén từ `ua_detrac_deliverables.zip`) từ máy tính → giao diện Gradio sẽ tự khởi chạy kèm link công khai.

### Cách 3: Chạy Demo offline trên máy cá nhân (không cần Internet)
```bash
# 1. Cài đặt thư viện (1 lần duy nhất)
pip install ultralytics gradio opencv-python pandas

# 2. Giải nén best_detrac_yolov8s.pt từ ua_detrac_deliverables.zip vào thư mục dự án rồi chạy:
python app_demo.py --weights best_detrac_yolov8s.pt
```
Mở trình duyệt tại `http://127.0.0.1:7860` để sử dụng giao diện đếm phương tiện trên Ảnh và Video.

---

## 5. Tài liệu báo cáo & Vấn đáp
Xem chi tiết dàn ý **14 Slide PowerPoint** và bộ **15 câu hỏi vấn đáp** tại [SLIDE_AND_QA_GUIDE.md](./SLIDE_AND_QA_GUIDE.md).
