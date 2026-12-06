# HƯỚNG DẪN LÀM SLIDE POWERPOINT (20%) & ÔN THI VẤN ĐÁP (50%)

Tài liệu này đi kèm với notebook [project_detect_car.ipynb](file:///g:/deep_learning/project_detect_car.ipynb) và ứng dụng demo [app_demo.py](file:///g:/deep_learning/app_demo.py).

---

## PHẦN A: HƯỚNG DẪN CHẠY NHANH TRÊN GOOGLE COLAB

1. Mở [Google Colab](https://colab.research.google.com/) → **File → Upload notebook** → chọn `project_detect_car.ipynb`.
2. Chọn GPU: **Runtime → Change runtime type → Hardware accelerator: T4 GPU** (hoặc L4/A100 nếu có Colab Pro).
3. Ở **Cell 0.3**:
   - Giữ mặc định `DATA_SOURCE = "kagglehub"` (nhanh nhất, tải trực tiếp từ Kaggle vào ổ cứng Colab, không cần upload 10GB lên Google Drive).
   - Bật `SAVE_TO_DRIVE = True` để sau khi train xong, Colab tự động lưu file trọng số `best_detrac_yolov8s.pt` và toàn bộ biểu đồ trong `outputs/charts/` vào Google Drive (`MyDrive/UA_DETRAC_Results`).
   - *Mẹo tiết kiệm thời gian*: Nếu chạy Colab miễn phí và muốn xong nhanh trong ~20 phút, bạn có thể đặt `RUN_FASTER_RCNN = False` hoặc `RUN_HIGHRES_TUNING = False` ở lần chạy thử đầu tiên, sau đó bật lại để lấy bảng so sánh đầy đủ.
4. Nhấn **Runtime → Run all**. Sau khi chạy xong, tải thư mục `outputs/charts/` về để chèn trực tiếp vào PowerPoint.

---

## PHẦN B: DÀN Ý SLIDE POWERPOINT CHI TIẾT (14 SLIDES — 20% ĐIỂM)

| Slide | Tiêu đề | Nội dung chính cần trình bày | Biểu đồ / Hình ảnh chèn vào |
| :---: | :--- | :--- | :--- |
| **1** | **Trang bìa** | Tên đề tài: *Đếm số lượng phương tiện trong ảnh giao thông bằng Deep Learning (UA-DETRAC)*. Tên nhóm, MSSV, Giảng viên hướng dẫn. | Ảnh giao thông có bounding box đẹp từ kết quả Demo. |
| **2** | **Đặt vấn đề & Mục tiêu** | Bài toán thực tế (giám sát lưu lượng, phân luồng giao thông). Thách thức: góc nhìn cao, xe ở xa nhỏ, che khuất (occlusion), thay đổi thời tiết/ban đêm. | 2–3 ảnh minh họa thách thức (trời tối, kẹt xe). |
| **3** | **Tổng quan Quy trình (Workflow)** | Sơ đồ khối 6 bước: EDA → Tiền xử lý → Huấn luyện & Đối chứng → Tinh chỉnh → Đánh giá (Detection + Counting) → Demo (Ảnh + Video). | Vẽ sơ đồ mũi tên ngang trên PowerPoint. |
| **4** | **Khám phá Tập dữ liệu UA-DETRAC** | 100 chuỗi video (60 Train / 40 Test), độ phân giải 960×540. **Nhấn mạnh 3 đặc thù**: (1) 4 nhãn thực tế là `car, bus, van, others` (không có xe máy); (2) Mất cân bằng lớp mạnh (`car` > 80%); (3) Rất nhiều đối tượng nhỏ (`< 32×32 px`). | `01_eda_overview.png` |
| **5** | **Đặc thù `ignored_region` & Tiền xử lý** | Giải thích tại sao phải: (1) Chia tập theo **chuỗi video** (48 Train / 12 Val / 40 Test) để chống *Data Leakage*; (2) Subsampling `stride=15` giảm dư thừa frame; (3) Mask `ignored_region` bằng màu xám `(114, 114, 114)` để tránh phạt False Positive oan. | `02_eda_samples_ignored_region.png` & `03_preprocessed_sanity_check.png` |
| **6** | **Kỹ thuật & Kiến trúc Mô hình** | So sánh **One-stage (YOLOv8)** vs **Two-stage (Faster R-CNN)**. Trình bày kiến trúc YOLOv8: Backbone (`CSPDarknet + C2f + SPPF`), Neck (`PAN-FPN`), Head (`Anchor-free Decoupled Head`), Loss (`BCE + CIoU + DFL`). | Sơ đồ kiến trúc YOLOv8 + bảng so sánh ngắn One-stage vs Two-stage. |
| **7** | **Cơ chế Đếm Phương tiện** | Trên **ảnh tĩnh**: Detection → lọc `Confidence` → `NMS (IoU)` → gom nhóm đếm theo lớp. Trên **video (Bonus)**: kết hợp **ByteTrack** (gán ID duy nhất) + vạch đếm (Line Crossing) để không đếm trùng. | Sơ đồ luồng xử lý + ảnh minh họa vạch đếm. |
| **8** | **Thiết lập Thực nghiệm** | Môi trường PyTorch trên GPU Colab (T4), Optimizer `AdamW`, Cosine LR, Augmentation (`Mosaic`, `MixUp`, `HSV`). Liệt kê 4 kịch bản thực nghiệm (Baseline COCO, YOLOv8n, YOLOv8s, Faster R-CNN). | Bảng cấu hình siêu tham số. |
| **9** | **Kết quả Detection & So sánh Mô hình** | Bảng so sánh từ `results_summary.csv`: `mAP@0.5`, `mAP@0.5:0.95`, `MAE`, `RMSE`, `FPS`. Nêu bật mức cải thiện vượt trội khi Fine-tune so với Zero-shot COCO và tốc độ vượt trội so với Faster R-CNN. | Bảng từ `results_summary.csv`, `05_test_confusion_matrix_normalized.png`, `05_test_PR_curve.png` |
| **10** | **Tinh chỉnh Mô hình (Ablation Study)** | (1) Tăng độ phân giải `640 → 960` giúp bắt xe nhỏ tốt hơn. (2) Quét lưới `(conf, iou)` trên tập Val chứng minh ngưỡng tối ưu cho **MAE đếm xe** khác ngưỡng mặc định của Detection. | `04_postprocessing_tuning.png` |
| **11** | **Kết quả Đếm (Counting) & Thời tiết** | Đánh giá trên 40 chuỗi Test độc lập: `MAE`, `RMSE`, `R²`, `Within ±1 Accuracy`. Phân tích MAE theo từng lớp và theo 4 điều kiện thời tiết (`sunny`, `cloudy`, `rainy`, `night`). | `06_test_counting_analysis.png` |
| **12** | **Phân tích Lỗi (Error Analysis)** | Chỉ ra 4 nguyên nhân gây sai số đếm lớn nhất: (1) Xe bị che khuất nặng khi tắc đường; (2) Chói đèn pha ban đêm / trời mưa; (3) Nhầm lẫn giữa `car` và `van`; (4) Xe ở rìa khung hình bị cắt xén (`truncation`). | `07_error_analysis_worst_cases.png` |
| **13** | **Demo Trực tiếp** | Chuyển sang trình duyệt mở giao diện **Gradio Web UI**: (1) Test ảnh UA-DETRAC; (2) Chuyển chế độ COCO test ảnh giao thông Việt Nam có xe máy; (3) Chạy Tab Video ByteTrack. | Chụp sẵn 1 ảnh backup giao diện Gradio phòng mất mạng. |
| **14** | **Kết luận & Hướng phát triển** | Tóm tắt kết quả đạt được. Hạn chế (chưa có nhãn xe máy trong UA-DETRAC, lỗi ban đêm). Hướng phát triển: gộp thêm dataset giao thông VN (xe máy), nén mô hình sang TensorRT/ONNX để chạy trên camera biên (Edge). | — |

---

## PHẦN C: BỘ 15 CÂU HỎI VẤN ĐÁP KINH ĐIỂN (50% ĐIỂM)

### Nhóm 1: Dữ liệu & Tiền xử lý
1. **Đề bài yêu cầu đếm cả xe máy và xe tải, tại sao mô hình chỉ có 4 lớp `car, bus, van, others`?**
   - *Trả lời*: Vì tập dữ liệu chuẩn UA-DETRAC được quay trên các tuyến đường lớn/cao tốc tại Trung Quốc (hạn chế xe máy), file XML gốc chỉ định nghĩa đúng 4 lớp `car`, `bus`, `van`, `others` (trong đó `others` chủ yếu là xe tải/xe chuyên dụng). Để đảm bảo tính khoa học, nhóm huấn luyện chuẩn trên 4 lớp này và tích hợp thêm chế độ **COCO (`motorcycle, car, bus, truck`)** trong ứng dụng Demo để kiểm thử thực tế trên ảnh giao thông Việt Nam có xe máy.
2. **Tại sao không trộn ngẫu nhiên toàn bộ ảnh rồi chia 80/20 Train/Val?**
   - *Trả lời*: Vì UA-DETRAC là dữ liệu video 25 fps, các frame liên tiếp gần như giống hệt nhau về bối cảnh và vị trí xe. Nếu chia ngẫu nhiên theo ảnh sẽ xảy ra **Data Leakage** (rò rỉ dữ liệu): mô hình học thuộc lòng nền đường và xe ở frame `t` rồi dự đoán quá dễ dàng ở frame `t+1`, làm điểm Val cao ảo nhưng kém khi gặp camera mới. Nhóm chia theo **chuỗi video (sequence-level)** để đánh giá đúng khả năng tổng quát.
3. **Tại sao lại lấy mẫu `stride = 15` thay vì dùng toàn bộ ~82.000 ảnh?**
   - *Trả lời*: Các frame kế tiếp chứa lượng thông tin trùng lặp rất lớn (redundancy). Lấy mẫu 1/15 frame giữ nguyên toàn bộ 60 bối cảnh camera và điều kiện thời tiết, nhưng giảm thời gian huấn luyện đi ~15 lần và hạn chế overfitting vào các chuỗi video dài.
4. **`ignored_region` trong XML là gì và tại sao phải che (mask) đi?**
   - *Trả lời*: Là các vùng xa camera hoặc bị che khuất mà người gán nhãn cố tình bỏ qua (không vẽ box). Nếu không che đi, khi mô hình phát hiện đúng một chiếc xe ở vùng đó, hàm loss vẫn phạt là **False Positive**, làm nhiễu quá trình học. Nhóm tô vùng này bằng màu xám `(114, 114, 114)` — trùng với màu padding letterbox của YOLO.

### Nhóm 2: Kiến trúc Mô hình & Lý thuyết Deep Learning
5. **Khác nhau giữa One-stage (YOLOv8) và Two-stage (Faster R-CNN)? Tại sao chọn YOLOv8 làm mô hình chính?**
   - *Trả lời*: Two-stage (Faster R-CNN) chia làm 2 bước: RPN đề xuất vùng ứng viên (Region Proposals) rồi mới phân loại & tinh chỉnh box → chính xác tốt nhưng tốc độ chậm (FPS thấp). One-stage (YOLOv8) dự đoán trực tiếp tọa độ và xác suất lớp trong 1 lần lan truyền xuôi → tốc độ nhanh gấp nhiều lần (đáp ứng real-time cho camera giao thông), trong khi độ chính xác trên UA-DETRAC tương đương hoặc cao hơn nhờ kiến trúc mới (`C2f`, `PAN-FPN`, Anchor-free).
6. **YOLOv8 khác gì các đời YOLO cũ (như YOLOv5)?**
   - *Trả lời*: 3 cải tiến lớn: (1) Thay khối `C3` bằng `C2f` giúp luồng gradient phong phú hơn; (2) Chuyển từ **Anchor-based** sang **Anchor-free** (không cần thiết kế trước anchor boxes bằng k-means, tổng quát tốt hơn cho các tỷ lệ khung hình xe khác nhau); (3) **Decoupled Head** tách riêng nhánh phân loại và nhánh hồi quy tọa độ.
7. **Giải thích hàm Loss của YOLOv8?**
   - *Trả lời*: Gồm 3 thành phần:
     - **BCE (Binary Cross-Entropy)**: cho nhánh phân loại lớp.
     - **CIoU (Complete IoU) Loss**: tối ưu độ chồng lấn diện tích, khoảng cách tâm và tỷ lệ khung hình (aspect ratio) giữa box dự đoán và ground truth.
     - **DFL (Distribution Focal Loss)**: học phân bố xác suất rời rạc cho 4 cạnh bounding box giúp định vị biên chính xác hơn khi xe bị che khuất mờ.
8. **NMS (Non-Maximum Suppression) hoạt động như thế nào?**
   - *Trả lời*: Khi mô hình sinh ra nhiều bounding box chồng lấn lên cùng một chiếc xe: (1) Chọn box có `Confidence` cao nhất giữ lại; (2) Tính `IoU` giữa box đó với các box còn lại cùng lớp; (3) Loại bỏ mọi box có `IoU > iou_threshold`; (4) Lặp lại cho đến hết. Trong bài toán đếm, NMS cực kỳ quan trọng vì nếu không có NMS, 1 xe sẽ bị đếm thành 3–5 xe.
9. **Tại sao tăng `imgsz` từ 640 lên 960 lại giúp cải thiện kết quả?**
   - *Trả lời*: Ảnh gốc UA-DETRAC có kích thước 960×540 và chứa rất nhiều xe ở xa kích thước nhỏ (`< 32×32 px`). Khi nén xuống 640px, các xe nhỏ chỉ còn vài pixel trên feature map cuối nên dễ bị bỏ sót (False Negative). Giữ độ phân giải 960px bảo toàn chi tiết cho nhánh P3 của PAN-FPN.

### Nhóm 3: Đánh giá, Tinh chỉnh & Ứng dụng Thực tế
10. **Giải thích `mAP@0.5` và `mAP@0.5:0.95`?**
    - *Trả lời*: `AP` là diện tích dưới đường cong Precision–Recall của 1 lớp; `mAP` là trung bình AP của tất cả các lớp. `mAP@0.5` coi một dự đoán là đúng (TP) nếu `IoU >= 0.5`. `mAP@0.5:0.95` tính trung bình mAP tại 10 ngưỡng IoU từ `0.50` đến `0.95` (bước nhảy `0.05`) — thước đo khắt khe hơn về độ khớp tọa độ box.
11. **Tại sao ngoài mAP nhóm còn đánh giá thêm MAE và RMSE?**
    - *Trả lời*: Vì mục tiêu cuối cùng của đề tài là **Đếm số lượng phương tiện**. Một mô hình có mAP cao vẫn có thể đếm sai nếu ngưỡng `conf` đặt chưa hợp lý. `MAE` cho biết trung bình mỗi ảnh đếm lệch bao nhiêu xe, còn `RMSE` phạt nặng các ảnh bị lệch nhiều xe (ví dụ lúc tắc đường).
12. **Tại sao ngưỡng `conf` tối ưu cho MAE đếm xe lại khác ngưỡng mặc định (0.25) của Detection?**
    - *Trả lời*: Khi đánh giá mAP, ta muốn Recall cao nên giữ `conf` thấp (0.001–0.25) để vẽ toàn bộ đường cong PR. Nhưng khi đếm thực tế, `conf` quá thấp sinh ra nhiều box nhiễu (đếm thừa), còn `conf` quá cao làm sót xe ở xa (đếm thiếu). Cần quét ngưỡng trên tập Val để cân bằng điểm giao giữa False Positive và False Negative (tối thiểu hóa MAE).
13. **Mất cân bằng lớp (`car` chiếm >80%) ảnh hưởng thế nào đến kết quả?**
    - *Trả lời*: Mô hình dễ đạt AP rất cao trên `car`, nhưng AP thấp hơn trên `others` và hay nhầm lẫn giữa `van` với `car` (nhìn rõ trên Confusion Matrix). Dùng `Mosaic`, `MixUp` và đánh giá riêng từng lớp (per-class AP & MAE) giúp phát hiện và giảm thiểu tác động này.
14. **Nếu áp dụng đếm xe trên video mà chỉ cộng dồn số xe từng frame thì bị lỗi gì? Giải quyết ra sao?**
    - *Trả lời*: Sẽ bị **đếm trùng lặp** hàng chục lần cùng một chiếc xe khi nó di chuyển qua nhiều frame. Giải pháp nhóm đã cài đặt là kết hợp thuật toán theo vết đa đối tượng **ByteTrack** (gán `track_id` cố định cho mỗi xe dựa trên Kalman Filter + IoU matching) kết hợp với **vạch đếm (Line Crossing)** — chỉ tăng biến đếm đúng 1 lần khi tâm xe cắt qua vạch.
15. **Hạn chế lớn nhất của hệ thống hiện tại và hướng cải tiến?**
    - *Trả lời*: (1) Khi xe bị che khuất nặng (tắc đường) hoặc ban đêm bị lóa đèn pha, mô hình vẫn còn đếm thiếu; (2) Tập UA-DETRAC thiếu dữ liệu xe máy. Hướng cải tiến: bổ sung tập dữ liệu giao thông Việt Nam (gán nhãn thêm `motorbike`), thử nghiệm kiến trúc Transformer (RT-DETR) xử lý che khuất tốt hơn, và tối ưu suy luận bằng TensorRT/ONNX.
