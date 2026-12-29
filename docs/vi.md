# OpenSight 0.11.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.11.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.11.0

OpenSight dùng chuyển động ảnh để [nối ID khi xe mất dấu tối đa 0,28 giây](occlusion.md). Dấu `~` cạnh ID cho biết khung xe được nối lại. Hệ thống không dùng hai khung nối lại để xác nhận một cặp va chạm. Tùy chọn `--v10` chạy chính sách cũ.

| Phép đo trên cùng dữ liệu | v0.10 | v0.11 |
|---|---:|---:|
| Nhận diện đồng thời cả hai xe chồng khung trong 22 cảnh | 734/2085 | 808/2085 |
| Cả hai xe giữ đúng ID từ khung trước | 685/2085 | 758/2085 |
| Báo đúng vị trí trong 1,5 giây trước va chạm | 45/77 | 47/77 |
| Báo đúng vị trí sớm ít nhất 0,5 giây trong khoảng đó | 28/77 | 27/77 |
| Đúng cặp xe có điểm cao nhất và vị trí va chạm | 8/18 | 8/18 |
| Video bình thường cũ có báo sai | 3/99 | 0/99 |
| Đoạn đối chứng mới có cảnh báo | 24/96 | 31/96 |

Recall theo vị trí của `guarded` đạt 61,04%. Trong 77 vụ mới có 64 vụ đâm ngang, 8 vụ va quệt bên hông, 3 vụ đâm sau và 2 vụ đối đầu. Hệ thống bỏ sót toàn bộ 8 vụ va quệt bên hông. Nhãn tâm xe do AI đánh dấu, chưa có người kiểm chứng độc lập. Chồng khung chỉ là dấu hiệu gián tiếp của che khuất. Số lần đổi sai ID trong 22 cảnh tăng từ 15 lên 21.

99 video bình thường đã được sử dụng khi phát triển. Bộ đối chứng mới lấy 4 giây đầu của 96 video khác có tai nạn đơn xe xảy ra từ giây thứ 6 trở đi. Có thể đã có tình huống nguy hiểm ở đầu video. Cảnh báo xuất hiện ở 15/45 góc cao, 3/14 góc đường và 13/37 cảnh thiếu sáng. Chưa chứng minh được báo sai dưới 5% ở mọi góc máy.

Dùng `opensight guard --source traffic.mp4 --require-pair` để chỉ phát cảnh báo va chạm khi có hai ID xe. Số đoạn đối chứng có cảnh báo giảm xuống 7/96, đồng thời số vụ đúng vị trí giảm xuống 28/77.

CPU Apple M5 Pro đạt 60,080653919027455 FPS và 64,64087842592488 FPS trong hai lần chạy mặc định, gồm giải mã và xử lý 5.686 khung hình trước va chạm. Tùy chọn `--parallel-depth` đạt 56,88048633760959 FPS ở lần thử riêng. Không phải video nào cũng vượt 60 FPS.

**Chỉ dùng cho nghiên cứu.** Không dựa vào cảnh báo này để đưa ra quyết định lái xe.

```sh
python -m benchmarks.real.occlusion_report
```

[Đối chiếu từng video](../benchmarks/real/v11/v11.csv) · [Phương pháp và số liệu đầy đủ](../benchmarks/RESULTS.md)
