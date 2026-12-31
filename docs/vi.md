# OpenSight 0.20.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.20.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.20.0

[Converge](converge.md) đối chiếu chuyển động của cùng cặp xe qua nhiều khung hình, kiểm tra xe nhập làn ở góc hẹp và dùng màu thân xe để loại một số trường hợp nối nhầm ID sau che khuất. Chế độ mặc định giữ nguyên. Bỏ `--fast` khi dùng camera trực tiếp.

```sh
opensight guard --source traffic.mp4 --converge --fast --jsonl runs/converge.jsonl
opensight guard --source traffic.mp4 --converge --confirm-pair --fast --jsonl runs/confirmed.jsonl
python -m benchmarks.real.converge_report
```

**Chưa có chế độ nào vừa báo sai dưới 5% trên các đoạn mới ở Carmel vừa cảnh báo sớm trên 60% sự kiện vòng xoay.**

| Tùy chọn | Đoạn đối chứng Carmel bị cảnh báo | Sự kiện vòng xoay có cảnh báo sớm |
|---|---:|---:|
| `--anticipate` | 29/72 | 34/51 |
| `--anticipate --verified-only` | 2/72 | 4/51 |
| `--converge` | 7/72 | 11/51 |
| `--converge --confirm-pair` (thử thêm) | 1/72 | 5/51 |

Mỗi đoạn đối chứng chỉ tính một lần dù có nhiều cảnh báo. Ba camera ở Carmel đều từng được dùng. Sáu đoạn mới có hình ảnh gần trùng dữ liệu cũ. Loại sáu đoạn này thì Converge vẫn báo ở 7/66 đoạn. Trong 51 sự kiện đã dùng để phát triển thuật toán có cả tình huống suýt va chạm. Chỉ cần một cảnh báo trong 1,5 giây trước mốc bắt đầu là được tính, kể cả khi sai cặp xe.

Trên bộ cũ, số vụ va chạm ngang được định vị tăng từ 16 lên 17 trong 32 vụ. Trên 24 video bổ sung, cả hai chế độ chỉ định vị được 8 vụ và khớp đúng cặp xe cùng vị trí ở 3/15 vụ có đánh dấu. Nguồn video có thể trùng các vụ cũ. Trong 164 lần hai xe chồng hình trên UA-DETRAC, cả hai chế độ giữ được hai ID sau khi tách ra ở 42 lần.

Trên Apple M5 Pro, Converge đạt 70.8353439183143 FPS gộp khi máy đồng thời chạy so khớp hình ảnh. Khi chạy lại riêng, tốc độ đạt 86.83604275300479 FPS gộp với 26/51 tệp vượt 60 FPS. Phép đo tính từ giải mã đến tạo báo cáo, chưa tính dựng hình và ghi tệp.

**Chỉ dùng cho nghiên cứu.** Không dựa vào cảnh báo để ra quyết định lái xe.

[Chi tiết từng video](../benchmarks/real/v20) · [Phương pháp và kết quả](../benchmarks/RESULTS.md)
