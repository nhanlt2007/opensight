# OpenSight 0.6.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.6.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.6.0

Chế độ mặc định giữ quy tắc của v0.5.1. Tùy chọn thử nghiệm `--context` dùng mạng tích chập kiểm tra chuyển động quanh vị trí cảnh báo ở hai độ phân giải. Mô hình mới tìm lại 7 trong số 91 vụ bỏ sót trước đây. Trên 64 vụ từ nguồn mới, nó tìm thêm 2 vụ và bỏ mất 2 vụ mà bản cũ đã tìm đúng.

| Nhóm | Guarded | Thêm `--context` | Review |
|---|---:|---:|---:|
| Tai nạn từ nguồn mới, phát hiện đúng | 20/64 | 20/64 | 51/64 |
| HWID12 góc cao, báo sai | 1/18 | 3/18 | 18/18 |
| Đoạn đối chứng trước tai nạn, có cảnh báo | 3/48 | 7/48 | 48/48 |
| Tai nạn cũ, phát hiện đúng | 21/112 | 28/112 | 85/112 |
| Video vòng xoay bình thường đã dùng khi phát triển, báo sai | 3/66 | 1/66 | 64/66 |

Một lần cảnh báo trong khung va chạm có nhãn với thời gian báo trước lớn hơn 0 và không quá 1,5 giây là đủ tính một ca đúng. Chỉ cần một cảnh báo va chạm trên toàn bộ clip bình thường là tính một ca báo sai. Đoạn đối chứng dài 8 giây kết thúc ít nhất 3 giây trước sự kiện. Chưa thể coi những đoạn này là video có nhãn bình thường.

Trên CPU Apple M5 Pro, tốc độ trung vị ba lần xuất MP4 từ video độc lập 1280×720 là 64.3988271860093 FPS ở chế độ mặc định và 61.616549928632644 FPS khi bật mô hình mới. Một số khung hình mất hơn 16,67 ms.

```sh
opensight guard --source traffic.mp4 --context --jsonl experimental.jsonl
opensight guard --source traffic.mp4 --jsonl guarded.jsonl
python -m benchmarks.real.context_report
```

[Phân tích 91 ca](../benchmarks/real/v06/misses.csv) · [Số liệu và phương pháp](../benchmarks/RESULTS.md) · [Mô hình mới](context.md)

**Không dùng để điều khiển xe.** Chưa đạt đồng thời mục tiêu phát hiện hơn 60% tai nạn và báo sai dưới 5% trên video độc lập. Xe đi cùng chiều, che khuất, mưa, góc máy và sai số ước lượng mặt đường vẫn gây lỗi. Trên 16 vụ đâm từ phía sau ở tập mới, mặc định chỉ phát hiện 1 vụ.
