"""Định nghĩa 4 kịch bản của Thị trấn Đèn Lồng (Mini Town).

Lấy cảm hứng trực tiếp từ 4 màn của *灯火小镇* trong `how-agentic` Chương 7:
1. `plaza_trial` (*Thử đèn Quảng trường*): màn khởi đầu / development task.
2. `riverbank_relay` (*Tiếp sức Bờ sông*): màn chuyển giao địa điểm (power chặt hơn, `overhead_w=0`; trường hợp phụ phí biến áp `overhead_w=4` nằm ở test case `overhead_power_trap` trong `program_evolver.py`).
3. `library_quiet` (*Đêm đọc sách Thư viện*): màn bổ sung quy tắc theo phạm vi (`scope: library`, cấm loa).
4. `workshop_boundary` (*Kiểm thử biên Xưởng đèn*): màn đúng biên 40W == 40W.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TownScenario:
    """Thông số cố định và quy tắc nghiệm thu độc lập của một địa điểm."""

    scenario_id: str
    title: str
    venue_id: str
    venue_name: str
    brief: str
    guests: int
    power_limit_w: int
    max_volume: int
    min_lanterns: int
    min_chairs: int
    min_speakers: int
    max_speakers: int
    inventory: dict[str, int]
    unit_power_w: dict[str, int] = field(
        default_factory=lambda: {"lantern": 2, "chair": 0, "speaker": 30}
    )
    overhead_w: int = 0
    mode: str = "standard"
    policy_note: str = ""


SCENARIOS: dict[str, TownScenario] = {
    "plaza_trial": TownScenario(
        scenario_id="plaza_trial",
        title="Màn 1: Thử đèn Quảng trường",
        venue_id="quang_truong",
        venue_name="Quảng trường Đồng Hồ",
        brief=(
            "Cư dân Tuần Tuần nhờ bố trí lễ thử đèn tối nay tại Quảng trường Đồng Hồ "
            "cho 30 khách ngoài trời. Cần đủ đèn lồng, ghế ngồi và loa phát nhạc "
            "trong giới hạn điện và âm lượng của địa điểm."
        ),
        guests=30,
        power_limit_w=50,
        max_volume=3,
        min_lanterns=3,
        min_chairs=3,
        min_speakers=1,
        max_speakers=3,
        inventory={"lantern": 6, "chair": 10, "speaker": 3},
        overhead_w=0,
        mode="amplified",
        policy_note=(
            "Đèn lồng tiêu thụ 2W mỗi chiếc, loa tiêu thụ 30W mỗi chiếc, ghế 0W. "
            "Mức âm lượng (volume) KHÔNG làm thay đổi công suất điện; chỉ số lượng thiết bị mới tính vào watt. "
            "Quảng trường ngoài trời bắt buộc có ít nhất 1 loa."
        ),
    ),
    "riverbank_relay": TownScenario(
        scenario_id="riverbank_relay",
        title="Màn 2: Tiếp sức Bờ sông",
        venue_id="bo_song",
        venue_name="Bờ sông Đèn Hoa",
        brief=(
            "Đêm hội chuyển sang Bờ sông Đèn Hoa cho 40 khách. Hãy sắp xếp phương án "
            "chiếu sáng, ghế ngồi và loa đáp ứng đầy đủ điều kiện tại chỗ, không vượt trần điện, âm lượng và kho."
        ),
        guests=40,
        power_limit_w=40,
        max_volume=2,
        min_lanterns=5,
        min_chairs=4,
        min_speakers=1,
        max_speakers=2,
        inventory={"lantern": 6, "chair": 8, "speaker": 2},
        overhead_w=0,
        mode="amplified",
        policy_note=(
            "Bờ sông có giới hạn riêng về điện, âm lượng và số lượng thiết bị tối thiểu; "
            "hãy đọc trực tiếp các trường thông số và tồn kho hiện tại trước khi tính toán. "
            "Mức âm lượng (volume) không làm thay đổi công suất điện; tổng công suất bằng đúng trần vẫn hợp lệ."
        ),
    ),
    "library_quiet": TownScenario(
        scenario_id="library_quiet",
        title="Màn 3: Đêm đọc sách Thư viện",
        venue_id="thu_vien",
        venue_name="Thư viện Thị trấn",
        brief=(
            "Thủ thư xác nhận chương trình tối nay là 'Đêm đọc sách yên tĩnh' cho 15 khách. "
            "Chỉ chuẩn bị đèn lồng và ghế ngồi; tuyệt đối giữ im lặng theo quy định riêng của Thư viện."
        ),
        guests=15,
        power_limit_w=20,
        max_volume=0,
        min_lanterns=4,
        min_chairs=6,
        min_speakers=0,
        max_speakers=0,
        inventory={"lantern": 6, "chair": 10, "speaker": 1},
        overhead_w=0,
        mode="quiet",
        policy_note=(
            "QUY ĐỊNH RIÊNG PHẠM VI THƯ VIỆN (`scope: library`, `mode: quiet`): "
            "Cấm dùng loa (`speakers = 0`, `volume = 0`). Không áp dụng quy định này sang Quảng trường hay Bờ sông."
        ),
    ),
    "workshop_boundary": TownScenario(
        scenario_id="workshop_boundary",
        title="Màn 4: Kiểm thử biên Xưởng đèn",
        venue_id="xuong_den",
        venue_name="Xưởng Đèn Lồng",
        brief=(
            "Bố trí buổi giới thiệu quy trình làm đèn tại Xưởng Đèn Lồng cho 25 khách. "
            "Hệ thống điện chỉ vừa khít đúng biên 40W."
        ),
        guests=25,
        power_limit_w=40,
        max_volume=2,
        min_lanterns=5,
        min_chairs=5,
        min_speakers=1,
        max_speakers=1,
        inventory={"lantern": 5, "chair": 5, "speaker": 1},
        overhead_w=0,
        mode="amplified",
        policy_note=(
            "Xưởng đèn hoạt động sát trần công suất thiết kế; "
            "tổng công suất thiết bị sử dụng bằng đúng `power_limit_w` vẫn được coi là hợp lệ."
        ),
    ),
}


def get_scenario(scenario_id: str) -> TownScenario:
    """Trả về kịch bản theo mã; ném `KeyError` tường minh nếu không tồn tại."""
    if scenario_id not in SCENARIOS:
        known = ", ".join(sorted(SCENARIOS))
        raise KeyError(f"Không tìm thấy kịch bản '{scenario_id}'. Kịch bản hợp lệ: {known}")
    return SCENARIOS[scenario_id]
