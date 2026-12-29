# OpenSight 0.15.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.15.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.15.0

Bật `--temporal` để xét chuyển động của cùng cặp xe qua nhiều khung hình, kể cả khi xe phía trước giảm tốc. Tùy chọn `--confirm-pair` yêu cầu ba lần ghi nhận cặp xe trong 0,4 giây trước khi gửi cảnh báo. Mặc định vẫn giữ chính sách cũ.

| Chỉ số | Recovery 0.14 | Temporal 0.15 | Temporal có xác nhận |
|---|---:|---:|---:|
| Cảnh báo trong 1,5 giây trước khi sự kiện bắt đầu | 10/51 | 13/51 | 5/51 |
| Cảnh báo từ 1,5 giây trước đến hết sự kiện | 27/51 | 33/51 | 15/51 |
| Đúng cặp xe trên các cảnh vòng xoay có đánh dấu | 8/19 | 8/19 | 6/19 |
| Đúng cặp xe trên các cảnh đâm sau HWID12 mới có đánh dấu | 2/9 | 2/9 | 1/9 |
| Video vòng xoay bình thường có báo động, đã dùng huấn luyện | 2/66 | 4/66 | 0/66 |

**Chưa đạt đồng thời các mục tiêu.** 51 video vòng xoay có cả vụ suýt va chạm và được dùng để chọn ngưỡng. Mốc 33/51 chỉ phản ánh khả năng phát hiện trong cửa sổ rộng trên tập phát triển. Điểm đánh dấu cặp xe do AI đọc từ ảnh, chưa có người độc lập xác nhận.

Trên 40 đoạn khác của bộ test UA-DETRAC, xác nhận cặp xe giảm số đoạn bị gắn cờ từ 7 xuống 2. Nhãn của bộ này dùng để theo dõi xe. Chưa đủ cơ sở kết luận tỷ lệ báo sai dưới 5% trên camera mới. Khi hai xe chồng hình, số lần giữ ổn định cả hai ID tăng từ 5.807 lên 5.865 trên 22.892 lần quan sát, số lần đổi ID tăng từ 33 lên 35.

Trên Apple M5 Pro, tốc độ gộp của Temporal trên 11.558 khung hình tăng từ 59.92753722289217 FPS khi chạy tuần tự lên **65.34493274420122 FPS** khi bật `--fast`. Số video vượt 60 FPS tăng từ 15/51 lên 22/51. Phép đo tính từ giải mã đến tạo báo cáo, chưa tính dựng hình và ghi kết quả. Tùy chọn `--fast` chỉ dùng với tệp cục bộ, thu nhỏ chiều rộng tối đa còn 1280 pixel, đọc trước một khung hình và ước lượng độ sâu song song với nhận diện xe.

```sh
opensight guard --source traffic.mp4 --temporal --fast --jsonl runs/temporal.jsonl
opensight guard --source traffic.mp4 --temporal --confirm-pair --jsonl runs/confirmed.jsonl
python -m benchmarks.real.temporal_report
```

**Chỉ dùng cho nghiên cứu.** Không dựa vào kết quả để quyết định lái xe. Trường `closing_pair` chỉ gợi ý cặp xe để xem lại, không kích hoạt cảnh báo.

[Chi tiết từng video](../benchmarks/real/v15) · [Phương pháp và kết quả](../benchmarks/RESULTS.md)
