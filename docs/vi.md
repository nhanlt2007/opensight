# OpenSight 0.22.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.22.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.22.0

[Consensus](consensus.md) yêu cầu hai mô hình cùng ghi nhận rủi ro ở một cặp xe đang áp sát trong vòng xoay. Khi xe bị che khuất một phần, bộ theo dõi đối chiếu vị trí dự đoán với hộp nhận diện mới. Chế độ này dành cho camera cố định. Cấu hình mặc định vẫn giữ nguyên.

```sh
opensight guard --source traffic.mp4 --consensus --fast --jsonl runs/consensus.jsonl
opensight guard --source traffic.mp4 --consensus --fast --confirm-pair --jsonl runs/confirmed.jsonl
python -m benchmarks.real.consensus_report
```

| Phép đo | Arc | Consensus |
|---|---:|---:|
| Đoạn bình thường bị cảnh báo trên 3 camera Carmel | 35/72 | 4/72 |
| Cảnh báo sớm vòng xoay | 37/51 | 14/51 |
| Đúng cặp xe cảnh báo sớm theo mốc đánh dấu | 4/19 | 3/19 |
| Đúng vùng và thời gian va chạm trong 20 clip bổ sung | 8/20 | 10/20 |
| Số lần đổi nhầm ID trên 1.500 khung hình mới | 25 | 21 |
| Giữ liên tục hai ID khi xe chồng hình | 14/63 | 15/63 |

**Chưa có cấu hình đạt đồng thời cả ba mục tiêu.** Mỗi đoạn Carmel bị cảnh báo chỉ tính một lần. Các đoạn mới đến từ ba camera đã từng dùng. Bật thêm `--confirm-pair` đưa tỷ lệ xuống 1/72 nhưng chỉ còn 6/51 cảnh báo sớm. Cấu hình này được đo bổ sung sau khi xem kết quả chính.

Tập phát triển vòng xoay gồm cả tình huống suýt va chạm. Chỉ cần một cảnh báo trong 1,5 giây trước mốc bắt đầu là được tính trúng, kể cả khi nhận nhầm cặp xe. Các clip bổ sung có thể chung nguồn với dữ liệu trước. Chưa có bằng chứng đạt recall sớm trên 60% ở camera mới.

Trên Apple M5 Pro, Consensus xử lý 11.558 khung hình ở tốc độ gộp 87,47 FPS. Có 26/51 video vượt 60 FPS. Phép đo gồm giải mã và tạo báo cáo, chưa tính vẽ giao diện hay ghi video. Chỉ dùng để nghiên cứu. Không dựa vào kết quả để lái xe hoặc điều khiển phương tiện.

[Chi tiết từng video](../benchmarks/real/v22) · [Phương pháp và kết quả](../benchmarks/RESULTS.md)
