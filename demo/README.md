# TAKA10 · Demo phát hiện mã độc PE (Docker)

Nạp một file `.exe` / `.dll` bất kỳ (≤ 50 MiB). Demo parse cấu trúc PE, token hóa, chạy mô hình
**Signature–Static Attention** (train trên EMBER2024) và hiển thị:

1. **Kết luận** – xác suất mã độc từ malware head, 3 mức:
   * ≥ 0,974 (ngưỡng calibration) → **MÃ ĐỘC**. Trên 5.045 mẫu holdout: 98,5% cảnh báo đúng, báo nhầm 1,15% file lành tính.
   * 0,5 – 0,974 → **NGHI NGỜ**. Ở ngưỡng 0,5 trên validation: precision 93,8%, recall 92,7%.
   * < 0,5 → **KHÔNG CẢNH BÁO** (không cảnh báo chưa phải bằng chứng file sạch).
2. **Vì sao (số liệu của file)** – bỏ riêng từng nhóm đặc trưng của chính file (entropy, section, DLL, API,
   header, chuỗi, chữ ký/hash), chấm lại và đo xác suất thay đổi bao nhiêu (Δ logit).
3. **Attention** – malware head chú ý vào token nào, vào nhánh Signature hay Static PE; self-attention từng nhánh;
   heatmap cross-attention Signature ↔ Static PE; xác suất khi tắt cross-attention.
4. **Phân tích file PE** – entropy từng section (đánh dấu ≥ 7,2 và section vừa ghi vừa thực thi), import theo DLL,
   API nhạy cảm, chuỗi đáng chú ý, overlay, chữ ký số, imphash, TLSH.
5. **MITRE ATT&CK → MBC → NIST** – khả năng suy ra từ import/section/chuỗi (kiểu capa), kèm bằng chứng;
   ánh xạ sang MBC, NIST CSF 2.0 và SP 800-53 Rev. 5.
6. **Họ mã độc** – xác suất 59 họ EMBER2024, ngưỡng từng họ và conformal; họ ngoài danh sách sẽ ra UNKNOWN.

## Chạy

Lần đầu (build image vài phút):

```bash
docker compose -f demo/compose.yaml up -d --build
```

hoặc double-click `demo/start_demo.command`, rồi mở http://127.0.0.1:8501.
Sau đó chỉ cần bật/tắt container **taka10-attention-demo** trong Docker Desktop (tab Containers).

## An toàn

* File chỉ được đọc byte; parser chạy trong tiến trình con bị giới hạn (không tạo được tiến trình, CPU 30 s,
  RAM 1 GiB, ghi tối đa 4 MiB). **File không bao giờ được chạy.**
* Container: user không đặc quyền, root filesystem read-only, bỏ mọi capability, `no-new-privileges`,
  chỉ mở cổng trên `127.0.0.1`.
* Checkpoint kiểm tra SHA-256 trước khi nạp; chuỗi trong file hiển thị như dữ liệu, không như HTML.
* Malware head là mức nghiên cứu (chưa qua release gate của dự án); đây không phải sản phẩm antivirus.
