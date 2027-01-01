# OpenSight 0.26.1

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.26.1 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.26.1

Chế độ `--screen` dành cho camera cố định. Trường `review_pairs` trong JSONL giữ lại các cặp nghi vấn của Continuity để xem lại. Chỉ trường `alerts` điều khiển cảnh báo trên màn hình, chuông và webhook. Chế độ mặc định và `--continuity` giữ nguyên.

```sh
opensight guard --source traffic.mp4 --continuity --fast --jsonl runs/turns.jsonl
opensight guard --source traffic.mp4 --screen --fast --jsonl runs/screen.jsonl
```

| Chỉ số | Continuity | Bật sàng lọc |
|---|---:|---:|
| Cảnh báo trong 1,5 giây trước sự kiện vòng xoay | 32/51 | 17/51 |
| Cặp xe đứng đầu khớp cả hai điểm | 5/19 | 4/19 |
| Đoạn đối chứng Carmel cũ có báo động | 58/162 | 5/162 |
| Đoạn Carmel ở thời điểm mới có báo động | 20/60 | 6/60 |
| Camera Street Scene mới có báo động | 0/30 | 0/30 |
| Cảnh báo sớm trên video bắt đầu sát va chạm | 1/25 | 3/25 |
| TAD có cảnh báo bất kỳ | 1/17 | 2/17 |
| FPS gộp trên Apple M5 Pro | 92,43 | 94,45 |

**Sàng lọc làm giảm số cảnh báo sớm ở vòng xoay.** Chỉ dùng khi chấp nhận bỏ sót để giảm báo sai. Tập 51 sự kiện đã dùng khi phát triển và có cả tình huống suýt va chạm. Dù đúng thời gian vẫn có thể nhầm xe. Chưa có bằng chứng cải thiện nhận diện xe bị khuất. Camera mới có 30 đoạn dài 5 giây từ một góc nhìn. TAD chỉ có nhãn cấp video. Có 28/51 video vượt 60 FPS khi đo riêng. Không dùng để lái xe hay điều khiển phương tiện.

[Chi tiết từng video](../benchmarks/real/screen) · [Báo cáo](../benchmarks/RESULTS.md) · [Cơ chế sàng lọc](guard.md#screening-notifications)
