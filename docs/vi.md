# OpenSight 0.5.0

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

## Kết quả v0.5.0

Trên CPU Apple M5 Pro, tốc độ trung vị khi xuất MP4 là 72,31 FPS ở cao tốc và 74,37 FPS ở cảnh đông xe. Đoạn 1.720 khung đạt 74,33 FPS. Có 488 khung mất hơn 16,67 ms. Thời gian tạo GIF được đo riêng.

Hệ thống dự báo bao trọn 341/353 quỹ đạo đủ điều kiện trong 2 giây, tương đương 96,60%. Bán kính trung bình giảm từ 64,16 m xuống 31,35 m. Camera vẫn dùng góc nhìn giả định 70 độ. Vùng dự báo còn rộng hơn nhiều làn xe.

| Chế độ | Đúng thời điểm và vị trí trên 112 vụ | Video bình thường bị báo nhầm | Cửa sổ 1,5 giây bị báo nhầm |
|---|---:|---:|---:|
| guarded | 23/112 | 23/66 | 33/739 |
| balanced | 49/112 | 62/66 | 406/739 |
| review | 85/112 | 64/66 | 665/739 |

Bộ thử gồm 48 clip cũ và 64 clip mới. Với 48 clip cũ, chế độ mặc định tăng từ 7 lên 12 vụ phát hiện đúng. Chỉ cần một điểm dự đoán nằm trong khung va chạm có nhãn trong 1,5 giây trước sự kiện là được tính đúng. Mỗi lần cập nhật có thể sinh tới ba điểm. Số cảnh báo cao làm tăng cơ hội trùng vị trí.

Dùng `opensight guard --source traffic.mp4 --policy review --jsonl candidates.jsonl` để rà soát ngoại tuyến. Cảnh báo chỉ dựa vào chuyển động ảnh không có TTC hoặc ID xe. Mô hình này dành cho camera cố định. Chế độ dashcam dùng quy tắc riêng.

**Chưa có chế độ nào đồng thời đạt recall trên 70% và báo sai dưới 5%.** Không dùng hệ thống để điều khiển xe hoặc quyết định an toàn.
