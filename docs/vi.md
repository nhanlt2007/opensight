# OpenSight 0.19.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.19.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.19.0

Chế độ mặc định được giữ nguyên. Dùng `--anticipate` để thử cảnh báo sớm trên camera cố định. Thêm `--verified-only` để chỉ nhận cảnh báo va chạm có thêm bằng chứng từ mô hình. Khi dùng nguồn trực tiếp, bỏ `--fast`.

```sh
opensight guard --source traffic.mp4 --anticipate --fast --jsonl runs/all.jsonl
opensight guard --source traffic.mp4 --anticipate --verified-only --fast --jsonl runs/verified.jsonl
python -m benchmarks.real.anticipation_report
```

| Phép đo | Junction 0.18 | Cả hai mức | Chỉ verified |
|---|---:|---:|---:|
| Sự kiện vòng xoay có cảnh báo sớm trên bộ phát triển | 4/51 | 34/51 | 4/51 |
| Video vòng xoay bình thường bị cảnh báo trên bộ phát triển | 0/66 | 3/66 | 0/66 |
| Video bình thường TAD bị cảnh báo | 6/127 | 6/127 | 6/127 |
| Đoạn đối chứng mới ở Carmel bị cảnh báo | 3/72 | 25/72 | 3/72 |

**Chưa đạt đồng thời hai mục tiêu về recall và báo sai.** Cảnh báo sớm được tính trong 1,5 giây trước mốc bắt đầu, kể cả tình huống suýt va chạm. Khi bật cả hai mức, có 28/51 cảnh báo trước ít nhất 0,5 giây và 5/19 sự kiện có đánh dấu khớp đúng cặp xe. Dữ liệu Carmel mới đến từ ba địa điểm đã biết.

Trên 36 video va chạm ngang bổ sung, cả hai phiên bản định vị được 11 vụ và xác định đúng cặp xe cùng vị trí ở 10/27 vụ có đánh dấu. Cả hai bỏ sót cả 7 vụ có mã nguồn video chưa từng dùng. 29 video còn lại có thể liên quan đến các vụ cũ. Trên UA-DETRAC, số lần giữ đúng hai ID sau khi xe che nhau tăng từ 34 lên 35 trong 135 lần, nhưng tổng số lần đổi nhầm ID tăng từ 49 lên 64.

Apple M5 Pro đạt 92.54051434955515 FPS gộp từ giải mã đến tạo báo cáo, chưa tính dựng hình và ghi tệp. Có 32/51 tệp vượt 60 FPS.

**Chỉ dùng cho nghiên cứu.** Nhãn `verified` do mô hình tự gán. Không dựa vào cảnh báo để ra quyết định lái xe.

[Chi tiết từng video](../benchmarks/real/v19) · [Phương pháp và kết quả](../benchmarks/RESULTS.md)
