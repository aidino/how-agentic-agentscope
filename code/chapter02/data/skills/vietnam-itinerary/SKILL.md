---
name: vietnam-itinerary
description: Quy trình kiểm tra lịch trình du lịch Việt Nam theo thời tiết, nhịp độ di chuyển, lưu và đọc lại (read-back) file kế hoạch.
---

# Kiểm duyệt lịch trình Việt Nam (`vietnam-itinerary`)

Khi lập hoặc chỉnh sửa lịch trình du lịch, hãy thực hiện đầy đủ các bước sau:

1. **Đọc đủ căn cứ:** Gọi `read_travel_doc` với `preferences.md` và `constraints.md` trước khi chọn điểm đến hay nơi lưu trú.
2. **Kiểm tra thời tiết (nếu có công cụ MCP thời tiết):** Gọi công cụ dự báo thời tiết cho đúng thành phố và số ngày. Với ngày có khả năng mưa buổi chiều (`rain_probability >= 50%` hoặc cảnh báo mưa chiều), **bắt buộc** đưa hoạt động ngoài trời (rừng thông, bờ hồ, đồi cao) lên buổi sáng và xếp hoạt động trong nhà (cà phê yên tĩnh, bảo tàng, dinh/nhà ga) vào buổi chiều.
3. **Giữ nhịp độ chậm & an toàn di chuyển:** Mỗi ngày tối đa 2–3 điểm chính, có khoảng nghỉ trưa, không xếp tự lái xe máy nếu hồ sơ từ chối, và tuân thủ giờ rời trung tâm ngày cuối (trước 16:00).
4. **Phân biệt dữ liệu mô phỏng và sự thật:** Luôn gắn ghi chú nhắc xác nhận lại giá phòng, dự báo thời tiết và giờ mở cửa thực tế.
5. **Lưu và hồi kiểm (Save + Read-back):** Trước khi lưu file `itinerary.md` bằng `save_plan`, gọi `read_plan` để lấy `expected_version` mới nhất. Nếu gặp `version_conflict`, đọc lại và hợp nhất thay vì ghi đè mù. Sau khi lưu xong, gọi `read_plan` một lần nữa để xác nhận nội dung trên đĩa khớp với phương án báo cho người dùng.
