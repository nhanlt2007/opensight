# OpenSight 0.24.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.24.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.24.0

[Persistence](persistence.md) học từ các cảnh giao thông bình thường mà mô hình cũ đánh giá là nguy hiểm. Trong vòng xoay, hệ thống kiểm tra cùng hai ID qua các lần quan sát. Đây là chế độ thử nghiệm cho camera cố định. Cấu hình mặc định và API Rust được giữ nguyên.

```sh
opensight guard --source traffic.mp4 --persistence --fast --jsonl runs/persistence.jsonl
python -m benchmarks.real.persistence_report
```

| Phép đo | Sustained | Persistence |
|---|---:|---:|
| Đoạn bình thường mới bị cảnh báo ở Carmel | 6/90 | 4/90 |
| Sau khi loại các đoạn có thể trùng hình | 6/80 | 4/80 |
| Đoạn Carmel của lần thử trước | 9/90 | 3/90 |
| Cảnh báo sớm vòng xoay | 16/51 | 12/51 |
| Cặp xe đứng đầu khớp mốc đánh dấu | 2/19 | 3/19 |
| Đúng cả cặp xe và vùng va chạm ngang | 4/15 | 4/15 |
| Video tai nạn TAD mới có ít nhất một cảnh báo | 9/24 | 7/24 |

**Chưa đạt đồng thời các mục tiêu.** Tỷ lệ báo sai gộp ở Carmel là 4,44% trên toàn bộ 90 đoạn mới, đúng 5% sau khi lọc trùng và 10% tại Rangeline / 116th. Ba camera này đều đã từng được dùng.

Tập phát triển vòng xoay gồm cả tình huống suýt va chạm. Chỉ cần một cảnh báo trong 1,5 giây trước mốc bắt đầu là được tính trúng về thời gian, kể cả khi nhận nhầm cặp xe. Kết quả giảm còn 12/51, tương đương 23,53%. TAD chỉ có nhãn theo video, nên không thể xác định cảnh báo có trước va chạm hay không.

Trên 1.500 khung hình UA-DETRAC bổ sung, cả hai chế độ đều đổi nhầm ID 17 lần. Tốc độ gộp của Persistence đạt 85,38 FPS trên Apple M5 Pro, trong đó 28/51 video vượt 60 FPS. Thời gian đo gồm giải mã và tạo báo cáo, chưa tính vẽ hay xuất video. Chỉ dùng để nghiên cứu. Không dựa vào cảnh báo để lái xe hoặc điều khiển phương tiện.

[Chi tiết từng video](../benchmarks/real/v24) · [Phương pháp và kết quả](../benchmarks/RESULTS.md)
