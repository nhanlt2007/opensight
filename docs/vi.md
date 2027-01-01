# OpenSight 0.25.1

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.25.1 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.25.1

Tùy chọn `--check-paths` kiểm tra khoảng cách dự báo của hai xe trước khi xếp hạng cảnh báo ở vòng xoay. Khi hai xe đi cùng hướng và có dấu hiệu giảm tốc, cả hai phải hiện rõ để được cộng điểm phanh. Bộ lọc dùng kích thước hộp xe trên ảnh. Đây là phép ước lượng, có thể sai khi bị che khuất hoặc hai xe có kích thước rất khác nhau. Chế độ mặc định và API Rust giữ nguyên.

```sh
opensight guard --source traffic.mp4 --foresight --fast --jsonl runs/all.jsonl
opensight guard --source traffic.mp4 --foresight --check-paths --fast --jsonl runs/paths.jsonl
```

| Chỉ số | Foresight | Thêm kiểm tra quỹ đạo |
|---|---:|---:|
| Cảnh báo trong 1,5 giây trước sự kiện vòng xoay | 31/51 | 20/51 |
| Cảnh báo trước ít nhất 1 giây | 21/51 | 11/51 |
| Cặp xe đứng đầu khớp cả hai điểm đánh dấu | 5/19 | 5/19 |
| Tỷ lệ đúng khi đã đưa ra cặp xe | 5/14 | 5/11 |
| Đối chứng Carmel dùng khi phát triển | 27/90 | 4/90 |
| Đối chứng Carmel ở thời điểm khác | 26/72 | 6/72 |
| Video tai nạn TAD mới có cảnh báo | 4/12 | 4/12 |
| FPS gộp trên Apple M5 Pro | 86,94 | 92,38 |

**Chưa đạt đồng thời hai mục tiêu.** Trên 72 đoạn tách riêng, báo sai còn 8,33%. Ba camera đã từng xuất hiện trong dữ liệu cũ. Tập phát triển 51 sự kiện gồm cả tình huống suýt va chạm và có thể tính đúng thời gian dù nhầm xe. TAD chỉ có nhãn ở cấp video trong lần đo này. Không có bằng chứng mới về cải thiện nhận diện cặp xe khuất. Cả 20 video ACCIDENT trùng tên gốc trong danh sách huấn luyện cũ và chỉ được dùng để kiểm tra hồi quy.

Có 28/51 video vượt 60 FPS khi bật bộ lọc. Phép đo tính từ giải mã đến tạo báo cáo, chưa tính vẽ hay xuất video. Chỉ dùng để nghiên cứu. Không dựa vào cảnh báo để lái xe hoặc điều khiển phương tiện.

[Chi tiết từng video](../benchmarks/real/paths) · [Phương pháp và kết quả](../benchmarks/RESULTS.md) · [Các chế độ Foresight](foresight.md)
