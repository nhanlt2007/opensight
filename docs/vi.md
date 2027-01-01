# OpenSight 0.27.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.27.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.27.0

Dùng `--balance` để xem cảnh báo ở camera cố định. Thêm `--repeat-pair` nếu muốn kiểm tra xem cả hai ID đã xuất hiện cùng nhau trong khoảng 40–600 ms trước đó chưa. Bộ lọc này có thể khiến cảnh báo đến muộn hoặc bị bỏ sót.

```sh
opensight guard --source traffic.mp4 --balance --fast --jsonl runs/balance.jsonl
opensight guard --source traffic.mp4 --balance --repeat-pair --fast --jsonl runs/repeated.jsonl
python -m benchmarks.real.balance_report
```

| Chỉ số | 0.26.1 Screen | 0.27 Balance | Có xác nhận lặp lại |
|---|---:|---:|---:|
| Cảnh báo sớm ở vòng xoay | 17/51 | 19/51 | 9/51 |
| Cảnh báo trước ít nhất một giây trong cửa sổ 1,5 giây | 10/51 | 11/51 | 2/51 |
| Đúng cặp xe xếp đầu | 4/19 | 4/19 | 2/19 |
| Đoạn Carmel bình thường có báo động, lượt cuối | 7/90 | 6/90 | 3/90 |
| Điểm tham khảo | 4.14/10 | 4.40/10 | 3.91/10 |

**Chưa đạt đồng thời hai mục tiêu.** Các cặp nghi vấn trong `approach_pairs` đạt 31/51 theo thời điểm, nhưng chỉ `alerts` được tính là cảnh báo. Tập 51 video có cả ca suýt va chạm và được dùng khi phát triển. Trên tám đoạn cắt đầu xe hoặc suýt cắt đầu xe tách riêng, cả Screen và Balance đều bỏ lỡ cảnh báo sớm. Lượt cuối dùng thời điểm mới tại ba camera Carmel đã biết. Khi bật xác nhận lặp lại, tỷ lệ báo sai gộp là 3/90. Riêng camera Rangeline / 116th vẫn báo sai 2/30 đoạn.

Trên UA-DETRAC, số cặp giữ ổn định ID khi chồng lấp tăng từ 1.004 lên 1.008 trên 2.385 lượt theo khung hình. Sau che khuất vẫn đúng 16/27 lượt. Trên Apple M5 Pro, tốc độ gộp là 91.45 FPS và 25/51 video vượt 60 FPS khi đo riêng. Không dùng để điều khiển xe hoặc quyết định an toàn.

Thang điểm tham khảo dành 4 điểm cho cảnh báo sớm, 3 cho báo sai, 2 cho cặp đúng và 1 cho tỷ lệ video vượt 60 FPS. Điểm báo sai giảm tuyến tính từ 3 xuống 0 khi tỷ lệ tăng từ 0% tới 20%.

[Dữ liệu từng video](../benchmarks/real/v27) · [Báo cáo và cách tính](../benchmarks/RESULTS.md) · [Hướng dẫn](guard.md#balance-on-fixed-cameras)
