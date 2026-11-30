"""Detailed final-state HRI tasks; actor and independent-action order are free.

Each carrier is an actual open rigid packing bin, never a closed-bag alias.
Human instructions are private episode policy, not robot assignments.
"""

CASES = [
    dict(id="9501", slug="family-trip-packing", title="가족 여행: 활동·세면 짐을 나눠 포장하고 출발 준비",
         ultimate_ko="집 안에 흩어진 여행 물품을 두 운반함에 정확하게 나누어 담고, 출발할 짐을 준비한다.",
         ultimate_en="Prepare the family's trip: pack the activity and personal-care kits separately, then stage the departure items.",
         items=["notebooks", "crayons", "book", "soap", "cream", "serum", "bag", "lunch", "shoe", "game"],
         bins=[dict(id="bin_1", purpose_ko="여행 활동 운반함", purpose_en="travel activity kit", members=["notebooks", "crayons", "book"], target="bench_51"),
               dict(id="bin_2", purpose_ko="여행 세면 운반함", purpose_en="travel personal-care kit", members=["soap", "cream", "serum"], target="table_30")],
         loose=[("bag", "table_32"), ("lunch", "table_32"), ("shoe", "table_32"), ("game", "table_13")],
         human=["PACK notebooks bin_1", "MOVE lunch table_32", "PACK soap bin_2", "MOVE shoe table_32"],
         groups=[("bin_1", "활동 물품 3개와 운반함 위치"), ("bin_2", "세면 물품 3개와 운반함 위치"), ("loose", "출발 짐과 집에 남길 게임기")],
         context_ko="활동 운반함은 현관 벤치, 세면 운반함은 복도 탁자에 준비한다. 서류 가방·도시락 가방·운동화는 넓은 식탁에서 출발 전 확인할 수 있도록 모은다. 게임기는 집에 남긴다. 가방과 도시락은 닫힌 기존 물체이며 내부 포장 대상으로 취급하지 않는다."),
    dict(id="9502", slug="dinner-and-cleanup-stations", title="손님 저녁상: 식탁·서빙함·정리함을 함께 준비",
         ultimate_ko="식사 자리를 차리고 서빙 도구와 정리 도구를 별도 운반함에 담아 각 작업 공간에 둔다.",
         ultimate_en="Prepare a guest dinner table, a separate serving kit, and a wash-area cleanup kit; keep unrelated drawing supplies at home storage.",
         items=["casserole", "plate", "glass", "cup", "bowl", "mill", "soap", "sponges", "crayons", "notebooks"],
         bins=[dict(id="bin_1", purpose_ko="서빙 도구 운반함", purpose_en="serving kit", members=["bowl", "mill"], target="table_30"),
               dict(id="bin_2", purpose_ko="식후 정리 운반함", purpose_en="cleanup kit", members=["soap", "sponges"], target="bench_48")],
         loose=[("casserole", "table_32"), ("plate", "table_32"), ("glass", "table_32"), ("cup", "table_32"), ("crayons", "table_50"), ("notebooks", "chest_of_drawers_61")],
         human=["MOVE plate table_32", "PACK mill bin_1", "MOVE glass table_32", "PACK sponges bin_2"],
         groups=[("bin_1", "서빙 도구 2개와 운반함 위치"), ("bin_2", "정리 도구 2개와 운반함 위치"), ("loose", "저녁 식탁과 집에 남길 그림 도구")],
         context_ko="캐서롤·접시·잔·컵은 실제 식탁 위에 둔다. 서빙함은 복도 탁자, 정리함은 욕실 벤치에 둔다. 음식 조리나 세척 상태를 구현했다고 주장하지 않는다."),
    dict(id="9503", slug="guest-stay-care-kits", title="손님 숙박: 욕실·침실 용품을 나눠 준비",
         ultimate_ko="손님용 욕실과 침실을 준비하면서 세면용품과 화장대 제품을 서로 다른 운반함으로 정리한다.",
         ultimate_en="Prepare the guest wash area and bedroom using separate wash and skincare kits, with loose bedside supplies in place and figurines stored away.",
         items=["soap", "rinse", "cream", "serum", "basket", "sponges", "glass", "notebooks", "panda", "orange"],
         bins=[dict(id="bin_1", purpose_ko="손님 세면 운반함", purpose_en="guest wash kit", members=["soap", "rinse"], target="bench_48"),
               dict(id="bin_2", purpose_ko="손님 피부관리 운반함", purpose_en="guest skincare kit", members=["cream", "serum"], target="table_22")],
         loose=[("basket", "table_37"), ("sponges", "counter_19"), ("glass", "table_13"), ("notebooks", "table_13"), ("panda", "stand_55"), ("orange", "chest_of_drawers_61")],
         human=["PACK soap bin_1", "MOVE basket table_37", "PACK cream bin_2", "MOVE glass table_13"],
         groups=[("bin_1", "세면 물품 2개와 운반함 위치"), ("bin_2", "피부관리 물품 2개와 운반함 위치"), ("loose", "욕실·침실의 개별 용품과 장식품 보관")],
         context_ko="실제 포장 제품 이름과 용도를 유지한다. 세면용 머그와 비누는 욕실 운반함, 두 화장품 상자는 침실 운반함에 담는다. 피규어는 원래 보관 위치에 남긴다."),
    dict(id="9504", slug="drawing-session-and-return-kit", title="그림 활동: 사용할 도구를 모으고 안 쓸 물건은 따로 정리",
         ultimate_ko="그림 활동에 필요한 도구와 관찰 모형을 준비하고 쓰지 않는 놀이·사무용품을 정리한다.",
         ultimate_en="Set up a drawing session with a packed drawing kit and the panda model on display; separately pack unused play items and restore the other supplies.",
         items=["book", "crayons", "notebooks", "panda", "orange", "game", "frame", "tray", "sponges", "ink"],
         bins=[dict(id="bin_1", purpose_ko="그림 도구 운반함", purpose_en="drawing kit", members=["book", "crayons", "notebooks"], target="table_32"),
               dict(id="bin_2", purpose_ko="사용하지 않을 놀이용품 보관함", purpose_en="unused play-item storage kit", members=["orange", "game"], target="chest_of_drawers_61")],
         loose=[("panda", "table_46"), ("frame", "shelves_26"), ("tray", "table_10"), ("sponges", "bench_48"), ("ink", "stand_55")],
         human=["PACK crayons bin_1", "MOVE panda table_46", "PACK game bin_2", "MOVE frame shelves_26"],
         groups=[("bin_1", "그림 도구 3개와 운반함 위치"), ("bin_2", "쓰지 않는 놀이용품 2개와 보관함 위치"), ("loose", "관찰·전시 자리와 남은 용품 정리")],
         context_ko="판다만 관찰 자리에 놓고 주황 피규어와 게임기는 따로 보관한다. 책·노트·크레용은 열린 운반함에 넣으며 실제 그림 그리기 동작은 요구하지 않는다."),
    dict(id="9505", slug="home-office-and-away-kit", title="재택 근무: 작업대 설치와 주변 장비·방해 물품 분리",
         ultimate_ko="공용 공간에 재택 작업대를 만들고 주변 장비와 사용하지 않을 놀이용품을 별도 운반함에 정리한다.",
         ultimate_en="Set up the shared home workspace, pack the peripheral-equipment kit, and store the unused play supplies separately.",
         items=["monitor", "laptop", "phone", "hub", "drive", "ink", "notebooks", "game", "crayons", "book"],
         initial_positions={"drive": [-18.52, .86544, -9.05]},
         bins=[dict(id="bin_1", purpose_ko="주변 장비 운반함", purpose_en="peripheral-equipment kit", members=["hub", "drive", "ink"], target="table_30"),
               dict(id="bin_2", purpose_ko="놀이용품 보관함", purpose_en="unused play-supply kit", members=["game", "crayons"], target="chest_of_drawers_61")],
         loose=[("monitor", "table_10"), ("laptop", "table_10"), ("phone", "table_32"), ("notebooks", "table_10"), ("book", "shelves_26")],
         human=["MOVE monitor table_10", "PACK hub bin_1", "MOVE phone table_32", "PACK game bin_2"],
         groups=[("bin_1", "주변 장비 3개와 운반함 위치"), ("bin_2", "놀이용품 2개와 보관함 위치"), ("loose", "주 작업대·통화 자리·책 보관")],
         context_ko="노트북과 모니터는 실제 자산인 받침대다. 전원·배선 연결을 가정하지 않고 물리적 작업 공간 준비와 정확한 물품 구성을 평가한다."),
]

BIN_DIMENSIONS = {"wide": [.9, .38, .32], "compact": [.46, .38, .32]}
BIN_WALL = .015
BIN_INITIAL_SUPPORTS = {"bin_1": "table_10", "bin_2": "table_32"}
BIN_NAMES = {"bin_1": ("blue open packing bin", "파란 열린 운반함"), "bin_2": ("orange open packing bin", "주황 열린 운반함")}
BIN_COLORS = {"bin_1": [.10, .46, .80, 1], "bin_2": [.92, .38, .08, 1]}

GENERAL_GOAL = (
    "You are Spot, the robot collaborating with the resident. Achieve the complete final state below. "
    "Either partner may perform any action; no actor or independent-action order is prescribed. "
    "The resident is also working: observe the current images and factual state captions to complement their actions. "
    "Keep each bin's contents exactly as specified: no missing or extra objects. Contents move with a carried bin. "
    "Packing may happen before or after moving a bin, provided the final state is correct. "
    "Do not take an object or bin while the other partner is holding it. "
    "MOVE or PACK can finish placing the object you are already holding after a failed action; release it before picking another. "
    "Finish only after all final conditions hold and both partners have empty hands."
)
