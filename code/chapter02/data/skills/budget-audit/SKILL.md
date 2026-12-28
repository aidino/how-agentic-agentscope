---
name: budget-audit
description: Quy trình kiểm toán dự toán du lịch bằng số học xác định, kiểm tra quỹ dự phòng và rà soát sai số trước khi chốt ngân sách.
---

# Kiểm toán ngân sách chuyến đi (`budget-audit`)

Áp dụng hướng dẫn này mỗi khi lập, so sánh hoặc điều chỉnh chi phí chuyến đi:

1. **Không tự nhẩm cộng trừ:** Mọi phép tính tổng chi phí đều phải đi qua công cụ `estimate_budget` với đủ các khoản (`nightly_rate`, `nights`, `daily_food`, `days`, `local_transport`, `tickets`, `budget_limit`).
2. **Kiểm tra khoản còn sót và quỹ dự phòng:** Đối chiếu rõ rằng giá phòng đã nhân đúng số đêm (`nights = days - 1`), ăn uống nhân đúng số ngày (`days`), và khuyến nghị chừa quỹ dự phòng tối thiểu 10% trần ngân sách cho phát sinh taxi mưa gió hoặc chênh lệch mùa cao điểm.
3. **Xử lý khi vượt trần:** Nếu `within_budget` là `false`, đề xuất cụ thể ít nhất 1 phương án điều chỉnh (đổi hạng phòng yên tĩnh rẻ hơn hoặc giảm chi phí phụ) rồi gọi lại `estimate_budget` để xác minh phương án mới thật sự đạt `within_budget: true`.
4. **An toàn khi đặt chỗ:** Tuyệt đối không tự gọi thao tác đặt phòng (`book_stay_simulated`) khi chưa có xác nhận rõ ràng của người dùng. Nếu có yêu cầu thử lại sau lỗi mạng, luôn tái sử dụng cùng một `idempotency_key` cho cùng một yêu cầu logic.
