# OpenSight 0.21.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.21.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.21.0

[Arc](arc.md) kết hợp hai mô hình chấm điểm chuyển động của từng cặp xe ở vòng xoay. Khi xe bị che một phần, hệ thống có thể dùng hai lần phát hiện liên tiếp khớp với luồng quang học để tiếp tục theo dõi. Chế độ mặc định giữ nguyên. Bỏ `--fast` khi dùng camera trực tiếp.

```sh
opensight guard --source traffic.mp4 --arc --fast --jsonl runs/all.jsonl
opensight guard --source traffic.mp4 --arc --verified-only --fast --jsonl runs/strict.jsonl
python -m benchmarks.real.arc_report
```

**Chưa có cấu hình nào vừa cảnh báo sớm trên 60% sự kiện vòng xoay vừa giữ báo sai dưới 5% trên các đoạn đối chứng Carmel.**

| Tùy chọn | Sự kiện có cảnh báo sớm | Đoạn đối chứng bị cảnh báo |
|---|---:|---:|
| `--converge` | 11/51 | 3/55 |
| `--arc` | 37/51 | 23/55 |
| `--arc --verified-only` | 11/51 | 1/55 |

Arc khôi phục cả 23 cảnh báo sớm bị mất ở bản trước. Trong 51 sự kiện đã dùng để phát triển thuật toán có cả tình huống suýt va chạm. Chỉ cần một cảnh báo trong 1,5 giây trước mốc bắt đầu là được tính. Khi đối chiếu thêm vị trí hai xe, chỉ 4/19 sự kiện có đánh dấu khớp với cặp xe được xếp hạng cao nhất.

Ba camera Carmel đều từng xuất hiện. Mỗi đoạn đối chứng bị báo chỉ tính một lần. Loại bảy đoạn có hình ảnh gần trùng dữ liệu cũ thì Arc vẫn báo ở 19/48 đoạn. Chỉ nhận mức `verified` giảm số này còn 1/48. Trên 81 lần xe chồng hình ở các đoạn mới của UA-DETRAC, Arc giữ đúng cả hai ID sau khi xe tách ra ở 24 lần, so với 17 lần của Converge.

Trên Apple M5 Pro, Arc xử lý 11.558 khung hình với tốc độ gộp 91.38530489090213 FPS. Có 31/51 tệp vượt 60 FPS. Phép đo tính từ giải mã đến tạo báo cáo, chưa tính dựng hình và ghi tệp.

**Chỉ dùng cho nghiên cứu.** Mức `verified` do mô hình tự gán. Không dựa vào cảnh báo để ra quyết định lái xe.

[Chi tiết từng video](../benchmarks/real/v21) · [Phương pháp và kết quả](../benchmarks/RESULTS.md)
