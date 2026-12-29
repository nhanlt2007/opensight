# OpenSight 0.14.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.14.0 https://github.com/nhanlt2007/opensight.git
cd opensight
python -m pip install "maturin>=1.10,<2"
python -m pip install -e ".[realtime,vision,test,evaluation]" --no-build-isolation
python -m opensight.bev_3d
python -m opensight.realtime --world
python examples/demo_video.py --backend metric --policy review
opensight guard --source traffic.mp4 --record hud.mp4 --jsonl tracks.jsonl
```

Hai lệnh chuẩn bị tải trọng số và xuất ONNX trên máy. Demo ghi MP4 và GIF. Radar bên phải hiển thị vận tốc ước lượng, mốc khoảng cách và vùng bất định của một đối tượng được chọn. Vòng đỏ đánh dấu vị trí dự đoán có xung đột. Đoạn minh họa không có nhãn tai nạn.

Dùng `--source 0 --show` cho webcam, `--source env:CAMERA_URL` cho luồng RTSP đã được phép truy cập. Chế độ `--dashcam` chỉ ước lượng chuyển động tương đối với camera. Tùy chọn `--bell` phát tín hiệu chuông nếu terminal hỗ trợ. Cần khai báo hướng đi hợp lệ để kiểm tra đi ngược chiều. Không bật webhook ngoài hệ thống khi chưa xác định nơi nhận dữ liệu.

## Kết quả v0.14.0

Tùy chọn `--recovery` dùng chuyển động trước khi xe phanh hoặc đổi hướng để tìm thêm nguy cơ. Hệ thống chỉ tiếp tục theo dõi một xe bị che trong thời gian ngắn nếu đã thấy cặp xe ít nhất hai lần. Khi hai cặp có điểm gần nhau và cùng liên quan đến một xe, phần bổ sung sẽ không tự gán cặp.

**Mặc định vẫn dùng quy tắc v0.13.** Tùy chọn mới phát hiện thêm 21 sự kiện trên 51 video vòng xoay mới, nhưng cũng tăng số cảnh báo trước khoảng sự kiện. Các video có thể cùng góc quay với dữ liệu cũ.

| Chỉ số | Mặc định | Bật `--recovery` |
|---|---:|---:|
| Cảnh báo trong 1,5 giây trước khi sự kiện bắt đầu | 2/51 | 10/51 |
| Cảnh báo từ 1,5 giây trước đến hết sự kiện | 6/51 | 27/51 |
| Đúng cặp xe ở cảnh đủ rõ để đánh dấu, chấm hồi cứu | 1/19 | 8/19 |
| Đúng cặp và vị trí đâm sau trên tập cũ | 3/7 | 3/7 |
| Video vòng xoay bình thường có báo động, đã dùng huấn luyện | 1/66 | 2/66 |
| Đoạn đầu của 34 video khác có cảnh báo | 1/34 | 5/34 |

51 video gồm cả va chạm và suýt va chạm. Cảnh báo đúng thời điểm có thể nhầm xe. Điểm đánh dấu do AI đọc từ ảnh, chưa được người độc lập xác nhận. Trong 5 video đâm sau HWID12 có đánh dấu, cả hai chế độ đều không cảnh báo kèm cặp xe trong khoảng chấm. Chưa đạt mục tiêu phát hiện trên 60% sự kiện hoặc xác nhận báo sai dưới 5% trên camera mới.

Trên Apple M5 Pro, chế độ mới đạt 74.85393206003542 FPS gộp trên 11.558 khung hình, gồm giải mã và xử lý, chưa tính dựng hình. Chỉ 23/51 video vượt 60 FPS.

```sh
opensight guard --source traffic.mp4 --recovery --jsonl runs/recovery.jsonl
python -m benchmarks.real.recovery_report
```

**Chỉ dùng cho nghiên cứu.** Không dựa vào kết quả để quyết định lái xe.

[Chi tiết từng video](../benchmarks/real/v14) · [Phương pháp và kết quả](../benchmarks/RESULTS.md)
