# OpenSight 0.23.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.23.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.23.0

[Sustained](sustained.md) kiểm tra lịch sử áp sát khi hai mô hình chuyển động cho điểm khác nhau. Với xe đi gần như ngược chiều, chế độ này chờ lần quan sát thứ hai. Đây là tùy chọn cho camera cố định. Cấu hình mặc định vẫn giữ nguyên.

```sh
opensight guard --source traffic.mp4 --sustained --fast --jsonl runs/sustained.jsonl
python -m benchmarks.real.sustained_report
```

| Phép đo | Consensus | Sustained |
|---|---:|---:|
| Đoạn bình thường bị cảnh báo ở Carmel | 3/90 | 9/90 |
| Cảnh báo sớm vòng xoay | 14/51 | 16/51 |
| Cảnh báo sớm ít nhất một giây | 3/51 | 5/51 |
| Cặp xe đứng đầu khớp mốc đánh dấu | 3/19 | 2/19 |
| Đúng cả cặp xe và vùng va chạm ngang | 4/15 | 4/15 |
| Đổi nhầm ID trên 1.500 khung hình bổ sung | 12 | 11 |
| Giữ liên tục hai ID khi xe chồng hình | 17/56 | 17/56 |

**Chưa đạt mục tiêu cảnh báo sớm trên 60%.** Tập phát triển gồm cả tình huống suýt va chạm. Một cảnh báo trong 1,5 giây trước mốc bắt đầu được tính trúng về thời gian, kể cả khi nhận nhầm xe. Mỗi đoạn Carmel bị cảnh báo chỉ tính một lần. Cả ba camera đều từng được dùng. Chưa thể suy rộng kết quả sang camera mới.

Khi thêm `--confirm-pair` vào `--sustained`, số đoạn Carmel bị cảnh báo giảm còn 1/90 nhưng số tình huống được cảnh báo sớm cũng giảm còn 8/51. Cả sáu đoạn báo sai tăng thêm khi chưa lọc đều ở Rangeline / 116th.

Khi đã biết thời điểm bắt đầu sự kiện, có thể xem lại bằng `python -m benchmarks.real.pair_review runs/sustained.jsonl --onset 9`. Thay 9 bằng thời điểm tính theo giây trong nhật ký. Trên 19 trường hợp vòng xoay có mốc, cách xem lại này chọn đúng 3 cặp. Với 15 vụ va chạm ngang, số vụ đúng cả cặp và vị trí giảm từ 4 xuống 3. Đây là phân tích sau sự kiện.

Trên Apple M5 Pro, Sustained đạt 77.74121975805915 FPS gộp trên 11.558 khung hình. Có 21/51 video vượt 60 FPS. Phép đo gồm giải mã và tạo báo cáo, chưa tính vẽ hoặc xuất video. Chỉ dùng để nghiên cứu. Không dựa vào cảnh báo để lái xe hay điều khiển phương tiện.

[Chi tiết từng video](../benchmarks/real/v23) · [Phương pháp và kết quả](../benchmarks/RESULTS.md)
