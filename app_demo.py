"""
Ứng dụng Demo độc lập (Gradio) cho đề án Đếm số lượng phương tiện giao thông (UA-DETRAC).
Cách chạy cục bộ (sau khi tải file best.pt từ Google Colab về):
    pip install ultralytics gradio opencv-python pandas
    python app_demo.py --weights best_detrac_yolov8s.pt
"""

import argparse
import time
from pathlib import Path

import cv2
import gradio as gr
import pandas as pd
from ultralytics import YOLO

CLASS_NAMES = ["car", "bus", "van", "others"]
ID_TO_CLASS = {i: c for i, c in enumerate(CLASS_NAMES)}
COCO_TRAFFIC_IDS = {
    2: "car (ô tô)",
    3: "motorcycle (xe máy)",
    5: "bus (xe buýt)",
    7: "truck (xe tải)",
}


def build_app(weights_path: str, imgsz: int = 960):
    detrac_model = YOLO(weights_path) if Path(weights_path).exists() else None
    coco_model = YOLO("yolov8s.pt")

    def predict_image(image_rgb, mode, conf_th, iou_th):
        if image_rgb is None:
            return None, pd.DataFrame(), "Vui lòng tải lên một ảnh giao thông."

        t0 = time.perf_counter()
        if mode.startswith("UA-DETRAC"):
            if detrac_model is None:
                return None, pd.DataFrame(), (
                    f"Không tìm thấy file weights `{weights_path}`. "
                    "Hãy tải `best.pt` từ Colab hoặc chuyển sang chế độ COCO General Traffic."
                )
            res = detrac_model.predict(image_rgb, conf=conf_th, iou=iou_th, imgsz=imgsz, verbose=False)[0]
            counts = {c: 0 for c in CLASS_NAMES}
            if res.boxes is not None:
                for cid in res.boxes.cls.cpu().numpy().astype(int):
                    if cid in ID_TO_CLASS:
                        counts[ID_TO_CLASS[cid]] += 1
        else:
            res = coco_model.predict(
                image_rgb,
                conf=conf_th,
                iou=iou_th,
                imgsz=640,
                classes=list(COCO_TRAFFIC_IDS.keys()),
                verbose=False,
            )[0]
            counts = {name: 0 for name in COCO_TRAFFIC_IDS.values()}
            if res.boxes is not None:
                for cid in res.boxes.cls.cpu().numpy().astype(int):
                    if cid in COCO_TRAFFIC_IDS:
                        counts[COCO_TRAFFIC_IDS[cid]] += 1

        annotated = cv2.cvtColor(res.plot(line_width=2), cv2.COLOR_BGR2RGB)
        ms = (time.perf_counter() - t0) * 1000
        total = sum(counts.values())
        df = pd.DataFrame({"Loại phương tiện": list(counts.keys()), "Số lượng": list(counts.values())})
        summary = f"### Tổng số phương tiện: **{total}** xe  |  Thời gian suy luận: **{ms:.1f} ms**"
        return annotated, df, summary

    def track_video(video_path, conf_th, line_ratio):
        if not video_path:
            return None, pd.DataFrame(), "Vui lòng tải lên một video MP4."
        if detrac_model is None:
            return None, pd.DataFrame(), f"Không tìm thấy file weights `{weights_path}`."

        cap = cv2.VideoCapture(video_path)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        line_y = int(H * line_ratio)

        out_path = "tracked_demo_output.mp4"
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

        tracker = YOLO(weights_path)
        seen_ids = {c: set() for c in CLASS_NAMES}
        crossed_ids = {c: set() for c in CLASS_NAMES}
        prev_y = {}

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            res = tracker.track(frame, conf=conf_th, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
            vis = res.plot(line_width=2)
            cv2.line(vis, (0, line_y), (W, line_y), (0, 255, 255), 2)

            if res.boxes is not None and res.boxes.id is not None:
                boxes = res.boxes.xyxy.cpu().numpy()
                ids = res.boxes.id.cpu().numpy().astype(int)
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for box, tid, cid in zip(boxes, ids, clss):
                    cname = ID_TO_CLASS.get(cid, "others")
                    cy = (box[1] + box[3]) / 2.0
                    seen_ids[cname].add(tid)
                    if tid in prev_y:
                        if (prev_y[tid] < line_y <= cy) or (prev_y[tid] > line_y >= cy):
                            crossed_ids[cname].add(tid)
                    prev_y[tid] = cy

            total_unique = sum(len(s) for s in seen_ids.values())
            total_crossed = sum(len(s) for s in crossed_ids.values())
            cv2.putText(
                vis,
                f"Unique: {total_unique} | Crossed Line: {total_crossed}",
                (15, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            writer.write(vis)

        cap.release()
        writer.release()

        df = pd.DataFrame(
            [
                {
                    "Loại phương tiện": c,
                    "Tổng xe duy nhất (ByteTrack)": len(seen_ids[c]),
                    "Xe đi qua vạch đếm": len(crossed_ids[c]),
                }
                for c in CLASS_NAMES
            ]
        )
        summary = (
            f"### Hoàn tất! Tổng xe duy nhất: **{df['Tổng xe duy nhất (ByteTrack)'].sum()}** "
            f"| Qua vạch: **{df['Xe đi qua vạch đếm'].sum()}**"
        )
        return out_path, df, summary

    with gr.Blocks(title="Đếm Phương Tiện Giao Thông - UA-DETRAC", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🚗 Demo Đếm Phương Tiện Giao Thông (PyTorch + YOLOv8)")
        with gr.Tabs():
            with gr.Tab("📷 Đếm trên Ảnh"):
                with gr.Row():
                    with gr.Column():
                        img_in = gr.Image(type="numpy", label="Ảnh giao thông")
                        mode_in = gr.Radio(
                            [
                                "UA-DETRAC Fine-tuned (car, bus, van, others)",
                                "COCO General Traffic (motorcycle, car, bus, truck)",
                            ],
                            value="UA-DETRAC Fine-tuned (car, bus, van, others)"
                            if detrac_model
                            else "COCO General Traffic (motorcycle, car, bus, truck)",
                            label="Chế độ mô hình",
                        )
                        conf_sl = gr.Slider(0.1, 0.8, value=0.35, step=0.05, label="Confidence Threshold")
                        iou_sl = gr.Slider(0.2, 0.9, value=0.60, step=0.05, label="IoU Threshold (NMS)")
                        btn_img = gr.Button("Phát hiện & Đếm xe", variant="primary")
                    with gr.Column():
                        img_out = gr.Image(label="Kết quả")
                        summary_out = gr.Markdown()
                        table_out = gr.Dataframe(label="Thống kê số lượng")
                btn_img.click(predict_image, [img_in, mode_in, conf_sl, iou_sl], [img_out, table_out, summary_out])

            with gr.Tab("🎬 Đếm trên Video (ByteTrack)"):
                with gr.Row():
                    with gr.Column():
                        vid_in = gr.Video(label="Video giao thông (.mp4)")
                        vid_conf = gr.Slider(0.1, 0.8, value=0.35, step=0.05, label="Confidence Threshold")
                        line_sl = gr.Slider(0.2, 0.85, value=0.60, step=0.05, label="Vị trí vạch đếm")
                        btn_vid = gr.Button("Chạy Tracking & Đếm xe", variant="primary")
                    with gr.Column():
                        vid_out = gr.Video(label="Video kết quả")
                        vid_summary = gr.Markdown()
                        vid_table = gr.Dataframe(label="Thống kê Video")
                btn_vid.click(track_video, [vid_in, vid_conf, line_sl], [vid_out, vid_table, vid_summary])

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="best_detrac_yolov8s.pt", help="Đường dẫn tới file best.pt")
    parser.add_argument("--imgsz", type=int, default=960, help="Kích thước ảnh suy luận")
    parser.add_argument("--share", action="store_true", help="Tạo link public Gradio")
    args = parser.parse_args()

    app = build_app(args.weights, args.imgsz)
    app.launch(share=args.share)
