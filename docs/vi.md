# OpenSight 0.3.0

[Trang chính](../README.md) · [Số đo và cách kiểm tra](../benchmarks/RESULTS.md) · [Hiệu chuẩn camera](calibration.md)

Cài Python 3.12 hoặc 3.13, Rust stable và trình liên kết. Trong môi trường Python riêng, chạy các lệnh sau.

```sh
git clone https://github.com/nhanlt2007/opensight.git
cd opensight
python -m pip install -e ".[realtime,video,vision,train,test,evaluation]"
python -m opensight.realtime
python examples/demo_video.py --backend realtime --dense
python examples/demo_video.py --backend realtime --output highway.mp4 --gif highway.gif
pytest -v
```

Lần đầu cần mạng để tải trọng số và video. Chế độ CPU nhận diện xe mỗi năm khung hình, dùng Lucas–Kanade ở giữa và cập nhật Rust trên từng khung. Trên Apple M5 Pro, bản có ống dự báo đạt trung vị 123,68 FPS khi ghi MP4. Cảnh đông xe phía đầu README đạt 151,71 FPS với tối đa 17 ID, chưa đủ dữ liệu để vẽ ống. Đồng hồ đo tốc độ xử lý. Video gốc phát 25 khung/giây, GIF phát 30 khung/giây.

```sh
python examples/demo_video.py --backend realtime --input traffic.mp4 --query car --query motorbike --label-interval 60 --rule "imminent collision" --output street.mp4 --gif street.gif --log events.jsonl
python train/train_ssl.py ./videos --steps 2000 --batch 16 --out runs/temporal.pt
```

Có thể thêm `--rule "loitering"` để đánh dấu xe dừng lâu hoặc `--rule "wrong-way vehicle" --direction 1 0` khi chiều hợp lệ từ trái sang phải. MobileCLIP ghép câu diễn đạt khác với ba quy tắc có sẵn. Xe chờ đèn đỏ cũng có thể kích hoạt cảnh báo dừng lâu.

Trên UA-DETRAC, 466/479 quỹ đạo đủ điều kiện nằm trọn trong vùng dự báo hai giây. Bán kính có thể rất rộng. Bán kính cố định thận trọng cũng cho cùng số lần trúng. Chưa thể kết luận ACI làm tăng tỷ lệ bao phủ hay đảm bảo 95% cho camera khác.

Trong 48 video tai nạn ACCIDENT, hệ thống cảnh báo đúng thời điểm và đúng vùng ở 20 video. Có 18 video phát cảnh báo cả trong cửa sổ đối chứng sớm hơn. Khi thiếu hình học camera, hệ thống dựa vào giao nhau trên mặt ảnh. **Chỉ dùng để nghiên cứu. Không dùng để điều khiển xe.**
