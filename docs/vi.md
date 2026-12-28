# OpenSight 0.8.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.8.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.8.0

Khi vùng chuyển động chưa có đủ hai xe, OpenSight kiểm tra lại vùng ảnh phóng to và theo dõi từng xe theo thời gian. Cảnh báo `image_pair` hiển thị hai mã bắt đầu bằng chữ I và đánh dấu điểm hai xe có thể chạm nhau. Nếu thiếu dữ liệu mặt đường, hệ thống vẫn giữ mã trên ảnh và bỏ qua TTC. Dùng `--no-participants` để đối chiếu với v0.7.

| Kết quả trên cùng video | Guarded v0.7 | Guarded v0.8 | Review |
|---|---:|---:|---:|
| Đúng vùng va chạm trong 1,5 giây cuối | 11/64 | 14/64 | 36/64 |
| Riêng đâm từ phía sau | 1/32 | 4/32 | 17/32 |
| Video bình thường góc cao báo sai | 1/48 | 1/48 | 48/48 |
| Toàn bộ video bình thường, gồm 48 video trên | 20/209 | 24/209 | 209/209 |
| Đoạn đối chứng trước tai nạn có cảnh báo | 2/16 | 3/16 | 16/16 |

Mỗi vụ được tính một lần nếu có ít nhất một cảnh báo trong vùng va chạm, sớm hơn tai nạn trên 0 và tối đa 1,5 giây. Có 8/64 vụ được cảnh báo đúng trước ít nhất 0,5 giây. Bất kỳ cảnh báo va chạm nào trong video bình thường đều tính là báo sai. Các đoạn đối chứng dài 6 giây từ video khác không có nhãn bình thường.

Trong 28 vụ đâm sau bị bỏ sót, 9 vụ không có cặp đề xuất, 14 vụ chỉ có dự đoán ngoài vùng va chạm và 5 vụ có dự đoán đúng vùng nhưng không phát cảnh báo tại đó. Trong 20 clip có hai tâm xe được AI đánh dấu trước khi chạy mô hình, 5 clip có cặp đề xuất đứng đầu khớp cả hai xe và 2 clip có cảnh báo khớp cả hai xe lẫn vị trí. Nhãn một khung hình chưa được kiểm chứng độc lập. Cả 12 clip khó xác định cặp vẫn nằm trong mẫu đo recall.

CPU Apple M5 Pro đạt trung vị 70.38303704631421 FPS khi xử lý và xuất MP4 từ video 1280×720. Trong lần chạy trung vị, 66/166 khung hình mất hơn 16,67 ms.

```sh
opensight guard --source traffic.mp4 --jsonl guarded.jsonl --record hud.mp4
python -m benchmarks.real.pair_report
```

[Chi tiết 32 vụ](../benchmarks/real/v08/audit.csv) · [Số liệu và phương pháp](../benchmarks/RESULTS.md) · [Mô hình và quy tắc](participants.md)

**Chỉ dùng cho nghiên cứu.** Recall đạt 21,875%, còn xa mục tiêu 60%. Báo sai dưới 5% ở góc cao nhưng vượt 5% trên toàn bộ video bình thường. Một số cảnh nền lặp lại giữa các video. Chưa thể suy rộng kết quả sang camera mới.
