# OpenSight 0.4.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone https://github.com/nhanlt2007/opensight.git
cd opensight
python -m pip install -e ".[realtime,vision,test,evaluation]"
python -m opensight.bev_3d
python -m opensight.realtime --world
python examples/demo_video.py --backend metric
opensight guard --source traffic.mp4 --record hud.mp4 --jsonl tracks.jsonl
```

Hai lệnh chuẩn bị tải trọng số và xuất ONNX trên máy. Demo ghi MP4 và GIF. Radar bên phải hiển thị vận tốc ước lượng, mốc khoảng cách và vùng bất định của một đối tượng được chọn. Vòng đỏ đánh dấu vị trí dự đoán có xung đột. Đoạn minh họa không có nhãn tai nạn.

Dùng `--source 0 --show` cho webcam, `--source env:CAMERA_URL` cho luồng RTSP đã được phép truy cập. Chế độ `--dashcam` chỉ ước lượng chuyển động tương đối với camera. Tùy chọn `--bell` phát tín hiệu chuông nếu terminal hỗ trợ. Cần khai báo hướng đi hợp lệ để kiểm tra đi ngược chiều. Không bật webhook ngoài hệ thống khi chưa xác định nơi nhận dữ liệu.

Trên Apple M5 Pro, tốc độ trung vị khi xuất MP4 là 90,98 FPS ở cảnh cao tốc và 88,51 FPS ở cảnh đông xe. Mô hình dùng góc nhìn giả định 70 độ. Sai số độ sâu trung bình tuyệt đối trên 10 ảnh KITTI là 5,35 m. Trong 353 quỹ đạo đủ điều kiện, 351 nằm trọn trong ống dự báo, nhưng bán kính cuối trung bình tới 64,16 m.

**Cảnh báo 3D còn bỏ sót nhiều vụ va chạm.** Chỉ 7/48 clip được cảnh báo đúng thời điểm và vị trí. Bản 0.3.0 trước đó đạt 20/48 với quy tắc trên ảnh. Hàng xe đông có cảnh báo ở 53/1.720 khung hình sau khi chỉnh bộ lọc trên chính đoạn này. Chưa có đủ nhãn để kết luận tỷ lệ báo sai. Chỉ dùng cho nghiên cứu, không dùng để điều khiển xe.
