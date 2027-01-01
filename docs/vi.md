# OpenSight 0.26.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.26.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.26.0

Chế độ thử nghiệm `--continuity` xét thay đổi tốc độ và hướng đi trước khi xếp hạng từng cặp xe. Chế độ này chỉ dành cho camera cố định. Khi bị che một phần, xe có thể giữ ID hiển thị thêm tối đa 240 ms. Vị trí ngoại suy mang cờ `extrapolated` và không được dùng để kích hoạt cảnh báo. Chế độ mặc định và API Rust giữ nguyên.

```sh
opensight guard --source traffic.mp4 --foresight --check-paths --fast --jsonl runs/paths.jsonl
opensight guard --source traffic.mp4 --continuity --fast --jsonl runs/turns.jsonl
```

| Chỉ số | Kiểm tra quỹ đạo 0.25.1 | Continuity 0.26.0 |
|---|---:|---:|
| Cảnh báo trong 1,5 giây trước sự kiện | 20/51 | 32/51 |
| Cảnh báo sớm ít nhất 1 giây trong khoảng đó | 11/51 | 22/51 |
| Cặp xe đứng đầu khớp cả hai điểm | 5/19 | 5/19 |
| Có ít nhất một cặp đúng trong các cảnh báo sớm | 5/19 | 6/19 |
| Đoạn bình thường có báo sai ở camera USF mới | 5/60 | 0/60 |
| Đoạn đối chứng có cảnh báo tại Carmel | 10/162 | 58/162 |
| Video tai nạn TAD có cảnh báo bất kỳ | 3/17 | 1/17 |
| FPS gộp trên Apple M5 Pro | 92,38 | 92,43 |

**Báo sai tăng mạnh tại Carmel.** Dữ liệu vòng xoay gồm cả tình huống suýt va chạm và đã dùng để chọn cấu hình. Một cảnh báo có thể đúng thời điểm nhưng sai cặp xe. Sáu video bình thường mới cùng một góc máy, mỗi video lấy mười đoạn dài mười giây. Chưa đủ căn cứ kết luận tỷ lệ báo sai dưới 5% ở nhiều camera. TAD chỉ có nhãn ở cấp video.

Trên AICC22-Custom và VNTraffic, cả hai chế độ giữ đúng hai ID đến cuối 13/70 lần hai hộp xe chồng lên nhau. Đây là kiểm tra theo dõi xe. Chưa có bằng chứng nhận diện tốt hơn cặp xe bị khuất trong tai nạn thật.

Có 25/51 video vượt 60 FPS. Phép đo tính từ giải mã đến tạo báo cáo, chưa tính vẽ hay xuất video. Chỉ dùng để nghiên cứu và xem lại video. Không dựa vào cảnh báo để lái xe hay điều khiển phương tiện.

[Chi tiết từng video](../benchmarks/real/v26) · [Phương pháp và kết quả](../benchmarks/RESULTS.md) · [Cách chấm điểm](foresight.md#continuity)
