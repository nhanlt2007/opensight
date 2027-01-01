# OpenSight 0.25.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.25.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.25.0

[Foresight](foresight.md) dùng lịch sử chuyển động của từng cặp xe để nhận ra tình huống áp sát. Khi xe khuất, hệ thống loại các điểm quang lưu nằm trên phương tiện che phía trước. Đây là tùy chọn thử nghiệm cho camera cố định. Chế độ mặc định và API Rust được giữ nguyên.

```sh
opensight guard --source traffic.mp4 --foresight --fast --jsonl runs/all.jsonl
opensight guard --source traffic.mp4 --foresight --confirm-road --fast --jsonl runs/road.jsonl
opensight guard --source traffic.mp4 --foresight --verified-only --fast --jsonl runs/strict.jsonl
```

| Chỉ số | Persistence | Foresight |
|---|---:|---:|
| Cảnh báo trong 1,5 giây trước sự kiện vòng xoay | 12/51 | 31/51 |
| Cảnh báo trước ít nhất 1 giây | 4/51 | 21/51 |
| Cặp xe đứng đầu khớp hai điểm đánh dấu | 3/19 | 5/19 |
| Đoạn đối chứng Carmel có cảnh báo | 4/90 | 27/90 |
| Còn đúng hai ID khi hết che khuất trên SVMOT | 1.164/2.269 | 1.168/2.269 |
| Video tai nạn TAD mới có cảnh báo | 9/24 | 9/24 |
| FPS gộp trên Apple M5 Pro | 92,93 | 86,94 |

**Chưa đạt đồng thời các mục tiêu.** Tỷ lệ 60,78% đo trên tập phát triển gồm cả tình huống suýt va chạm. Cảnh báo nhầm cặp vẫn có thể trúng về thời gian. Khi chỉ nhận cảnh báo có mức `verified`, báo sai trên Carmel giảm còn 1/90 nhưng chỉ còn 8/51 sự kiện được cảnh báo sớm.

Trên bốn cảnh SVMOT chưa dùng để chọn bộ lọc, `--confirm-road` giảm số video có cảnh báo từ 14/17 xuống 2/17. SVMOT có nhãn che khuất nhưng không xác nhận từng video có tai nạn hay không. Số lần đổi nhầm ID trên toàn bộ 30 chuỗi tăng từ 393 lên 397. Trên TAD, bộ lọc chỉ giữ cảnh báo ở 2/24 tệp. TAD không cung cấp mốc va chạm trong phép đo này.

Chỉ 24/51 video Foresight vượt 60 FPS riêng lẻ. Phép đo bao gồm giải mã đến tạo báo cáo, chưa tính vẽ hay xuất video. Chỉ dùng để nghiên cứu. Không dựa vào cảnh báo để lái xe hoặc điều khiển phương tiện.

[Chi tiết từng video](../benchmarks/real/v25) · [Phương pháp và kết quả](../benchmarks/RESULTS.md)
