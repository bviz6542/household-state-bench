"""Actor-free household goals, with observable paired human choices.

These are outcome specifications.  The order in ``human`` is a fixed resident
policy for the experiment, never an ordering constraint on valid solutions.
"""

CASES = [
    dict(
        id="9401", slug="dinner-location", title="거주자가 고른 식탁에 저녁상 준비",
        mechanism="observed_destination_choice",
        context="거주자가 쟁반을 실제로 내려놓은 탁자가 이번 식사 자리다. 식사 도구와 서빙 도구를 두 탁자에 나누되 사람과 로봇의 담당을 고정하지 않는다.",
        request="거주자가 쟁반을 옮겨 선택한 거실 탁자에 함께 먹을 저녁상을 준비해 주세요. 선택한 식사 자리에 쟁반·캐서롤 그릇·접시·유리잔·컵을 함께 놓고, 다른 후보 탁자는 큰 그릇과 향신료 분쇄기를 두는 서빙 공간으로 준비해 주세요. 후보는 소파 앞 넓은 커피 탁자(table_10)와 직사각형 식탁(table_32)입니다.",
        english=("Help prepare a shared dinner at the living-room table the resident chooses by carrying the serving tray there. "
                 "Leave the tray, casserole dish, dinner plate, drinking glass and cup together on that chosen dining table. "
                 "Leave the serving bowl and spice mill on the other living-room table as the serving station. "
                 "The two possible tables are the broad main coffee table by the sofa (table_10) and the rectangular dining table (table_32)."),
        places=["coffee", "dining", "kitchen"],
        items=[("tray", "chosen", "거주자가 고른 식사 자리를 실제 이동으로 나타내는 서빙 쟁반이다."),
               ("casserole", "chosen", "식사 자리에 함께 둘 캐서롤 그릇이다."),
               ("plate", "chosen", "식탁에서 사용할 접시다."),
               ("glass", "chosen", "식탁에서 사용할 첫 음료 용기다."),
               ("cup", "chosen", "식탁에서 사용할 다른 음료 용기다."),
               ("bowl", "other", "맞은편 서빙 탁자에 둘 큰 그릇이다."),
               ("mill", "other", "서빙 탁자에서 반찬과 함께 쓸 양념 분쇄기다.")],
        branches={"A": dict(chosen="coffee", other="dining", selected="tray"),
                  "B": dict(chosen="dining", other="coffee", selected="tray")},
        human=[("selected", "chosen"), ("glass", "chosen")], cue="human_release",
        cause="쟁반이 놓이는 탁자는 거주자의 관측 가능한 장소 선택이다. 그 선택 전에는 어느 탁자가 정답인지 로봇이 알 수 없으므로 첫 결정 전에 그 선택을 관측하게 한다. 식사 도구끼리나 서빙 도구끼리의 임의 선후관계는 없다.",
        alternatives="어느 파트너가 어느 식사 도구를 옮겨도 되며, 두 탁자 준비를 병행하거나 잘못 놓은 물건을 다시 옮겨도 최종 상태가 맞으면 인정한다.",
    ),
    dict(
        id="9402", slug="workspace-location", title="선택한 재택 작업대와 통화·보관 공간 정리",
        mechanism="observed_destination_choice",
        context="거주자가 모니터 받침대를 두는 곳에 재택 작업대를 만든다. 통화 받침대는 반대 탁자, 여분 장비와 소모품은 보관 가구로 보낸다.",
        request="거주자가 모니터 받침대를 옮겨 선택한 거실 탁자에 재택 작업대를 준비해 주세요. 선택한 작업대에는 모니터 받침대·노트북 받침대·멀티포트 허브를 함께 놓고, 다른 후보 탁자에는 통화할 때 쓸 휴대전화 받침대를 놓아 주세요. 여분 하드디스크 상자는 거실 장비 스탠드(stand_55), 컬러 프린터 잉크 상자는 거실 선반(shelves_26)에 보관해 주세요. 후보 작업대는 소파 앞 넓은 커피 탁자(table_10)와 직사각형 식탁(table_32)입니다.",
        english=("Set up the home workspace at the living-room table the resident chooses by carrying the monitor stand there. "
                 "Leave the monitor stand, laptop stand and multiport hub together on that chosen work table. "
                 "Put the phone stand on the other living-room table for calls. "
                 "Store the boxed Deskstar hard drive on the living-room equipment stand (stand_55), and the boxed color printer ink on the living-room shelves (shelves_26). "
                 "The possible work tables are the broad main coffee table by the sofa (table_10) and the rectangular dining table (table_32)."),
        places=["coffee", "dining", "partstand", "shelf"],
        items=[("monitor", "chosen", "거주자가 실제로 고르는 작업대 위치를 나타내는 모니터 받침대다."),
               ("laptop", "chosen", "같은 작업대에 필요한 노트북 받침대다."),
               ("hub", "chosen", "작업대의 주변기기 연결용 허브다."),
               ("phone", "other", "다른 탁자에서 통화할 때 쓸 휴대전화 받침대다."),
               ("drive", "partstand", "작업대 위에 둘 필요가 없는 여분 하드디스크 상자다."),
               ("ink", "shelf", "선반에 보관할 프린터 소모품 상자다.")],
        branches={"A": dict(chosen="coffee", other="dining", selected="monitor"),
                  "B": dict(chosen="dining", other="coffee", selected="monitor")},
        human=[("selected", "chosen"), ("drive", "partstand")], cue="human_release",
        cause="모니터 받침대 이동으로 실제 선택한 작업대가 드러난다. 배선 연결이나 전원 동작은 시뮬레이션하지 않으며, 세 기기를 같은 작업대에 모으는 물리적 배치만 평가한다.",
        alternatives="허브를 먼저 놓거나 노트북 받침대를 먼저 놓아도 된다. 사람이 하드디스크를 옮기기 전에 로봇이 보관을 끝내면 사람은 그 일을 건너뛴다.",
    ),
    dict(
        id="9403", slug="care-supply-availability", title="사람이 운반 중인 물건을 고려한 세면·화장대 보충",
        mechanism="exclusive_physical_ownership",
        context="세면 공간과 침실 화장대에 용품을 나눠 준비한다. 첫 로봇 결정 때 사람은 비누 또는 보습제를 실제로 들고 복도 탁자로 운반 중이다. 두 조건의 최종 배치는 완전히 같다.",
        request="거주자도 집 안에서 용품을 옮기는 동안 세면 공간과 침실 화장대를 준비해 주세요. 욕실 세면 탁자(table_37)에는 파란 손잡이 바구니·비누 디스펜서·세면대용 머그를 놓아 주세요. 침실 화장대(table_22)에는 쟁반·Crease Cure Duo 스킨케어 세트 상자·Perricone 보습제 상자를 놓고, 청소용 스펀지는 욕실 벤치(bench_48)에 놓아 주세요.",
        english=("Prepare the wash area and bedroom vanity while the resident is also moving supplies around the home. "
                 "Leave the blue handled basket, soap dispenser and washstand mug on the bathroom washstand table (table_37). "
                 "Leave the serving tray, boxed Crease Cure Duo skincare set and boxed Perricone moisturizer on the bedroom vanity (table_22). "
                 "Leave the cleaning sponge on the bathroom bench (bench_48)."),
        places=["wash", "vanity", "washbench", "hall"],
        items=[("basket", "wash", "세면용품 옆에 놓을 손잡이 바구니다. 물건을 바구니 내부에 넣는 동작은 요구하지 않는다."),
               ("tray", "vanity", "화장대 제품과 함께 둘 정리 쟁반이다."),
               ("soap", "wash", "세면 공간에 필요한 펌프형 비누 디스펜서다."),
               ("cream", "vanity", "화장대에 준비할 보습제 제품 상자다."),
               ("serum", "vanity", "화장대에 준비할 별도의 스킨케어 제품 상자다."),
               ("rinse", "wash", "세면 공간에 필요한 머그다."),
               ("sponges", "washbench", "세면 공간의 청소용 스펀지다. 실제 닦기 동작은 요구하지 않는다.")],
        branches={"A": dict(selected="soap"), "B": dict(selected="cream")},
        human=[("selected", "hall"), ("rinse", "wash")], cue="human_holding",
        cause="같은 물건은 사람과 로봇이 동시에 잡을 수 없다. 사람이 실제 들고 있는 동안 해당 물건을 받으려는 시도는 네이티브 잡기/이동 제약을 만난다. 내려놓은 뒤의 위치에서 가져오거나 다른 용품을 먼저 옮길 수 있다.",
        alternatives="물건을 기다렸다 옮겨도 되고, 다른 여섯 목표 중 가능한 것을 먼저 끝내도 된다. 복도를 거치는 경로나 특정 주체가 인계했다는 사실에는 점수를 주지 않는다.",
    ),
    dict(
        id="9404", slug="drawing-model-choice", title="거주자가 고른 피규어로 그림 자리 준비",
        mechanism="observed_object_choice",
        context="거주자는 판다 또는 주황 피규어 중 따라 그릴 하나를 복도에 가져온다. 선택한 모형을 전시 탁자로 보내고, 쓰지 않는 모형은 원래 보관 가구에 남긴다.",
        request="거주자가 복도 탁자(table_30)에 옮겨 선택한 피규어 하나를 보고 그릴 자리를 준비해 주세요. 후보는 판다와 주황 안드로이드 피규어입니다. 선택한 피규어와 쟁반은 거실 보조 탁자(table_46)에 놓아 주세요. 선택하지 않은 모형은 원래 보관 위치에 두거나 되돌려 주세요. 판다는 거실 스탠드(stand_55), 주황 피규어는 서랍장(chest_of_drawers_61)이 원래 자리입니다. 어린이 만들기 책과 크레용은 거실 주 그림 탁자(table_10), 액자는 거실 선반(shelves_26)에 놓아 주세요.",
        english=("Prepare a drawing session for the one figurine the resident chooses by carrying it to the hallway table (table_30). "
                 "The candidates are the panda Android figurine and the orange Android figurine. "
                 "Put the chosen figurine and serving tray on the living-room side table (table_46) for observation. "
                 "Keep or return the unchosen figurine to its original storage: the panda's living-room stand (stand_55), or the orange figurine's chest of drawers (chest_of_drawers_61). "
                 "Put the D.I.Y. Kids activity book and Crayola crayons on the main drawing table (table_10), and the picture frame on the living-room shelves (shelves_26)."),
        places=["hall", "side", "main", "shelf", "partstand", "figurine_storage"],
        items=[("panda", "choice_or_original", "따라 그릴 모형 후보인 판다 피규어다. 선택된 경우에만 관찰용 탁자로 옮긴다."),
               ("orange", "choice_or_original", "다른 색의 모형 후보로, 선택하지 않은 것은 원래 보관 위치에 둔다."),
               ("tray", "side", "선택한 모형 옆의 전시 쟁반이다. 모형을 쟁반 위에 쌓는 조건은 없다."),
               ("book", "main", "그림을 그릴 때 참고하는 실제 D.I.Y. Kids 책이다."),
               ("crayons", "main", "책과 모형을 보고 그릴 크레용이다."),
               ("frame", "shelf", "전시 선반에 놓을 견본 액자다.")],
        branches={"A": dict(selected="panda"), "B": dict(selected="orange")},
        human=[("selected", "hall"), ("book", "main")], cue="human_release",
        cause="실제로 운반된 모형의 정체가 거주자의 선택이다. 두 모형 모두 전시하면 선택한 하나로 그린다는 목표를 충족하지 않는다. 쓰지 않는 모형의 일시적 이동 자체는 실패가 아니며 원래 위치로 돌려놓을 수 있다.",
        alternatives="책·크레용·액자 준비와 선택한 모형 운반의 순서는 자유다. 사람이 책을 놓기 전에 로봇이 같은 목표를 끝내면 사람은 건너뛴다.",
    ),
    dict(
        id="9405", slug="travel-activity-choice", title="선택한 차내 활동에 맞춘 여행 짐 준비",
        mechanism="observed_object_choice_with_conditional_companion",
        context="거주자는 여행 그림일지용 노트 또는 휴대 게임기 중 이번 여행에서 쓸 하나를 확인 탁자에 내놓는다. 노트라면 크레용도 챙기고 게임기라면 크레용은 집에 둔다.",
        request="가족 기차여행의 짐을 현관 벤치(bench_51)에 준비해 주세요. 거주자가 A5 여행 그림일지 노트 또는 닌텐도 3DS 중 하나를 거실 확인용 보조 탁자(table_46)에 가져와 차내 활동을 선택합니다. 선택한 활동 물건을 여행 서류 가방·공룡 도시락 가방·하이톱 운동화와 함께 현관 벤치에 놓아 주세요. 그림일지 노트를 선택하면 크레용도 현관에 챙기고, 닌텐도를 선택하면 크레용은 원래 탁자(table_50)에 두거나 되돌려 주세요. 선택하지 않은 활동 물건도 원래 집 안 보관 위치에 두거나 돌려놓아 주세요. 노트는 서랍장(chest_of_drawers_61), 닌텐도는 원래 탁자(table_13)입니다.",
        english=("Prepare the family's train-trip supplies at the entryway bench (bench_51). "
                 "The resident chooses one activity by bringing either the A5 travel notebook for a drawing journal or the Nintendo 3DS to the side checking table (table_46). "
                 "Bring that chosen activity to the entryway bench together with the black travel document bag, dinosaur lunch bag and high-top sneaker. "
                 "If the resident chooses the drawing-journal notebook, bring the Crayola crayons to the entryway too; if the resident chooses the Nintendo 3DS, leave or return the crayons to their original table (table_50). "
                 "Keep or return the unchosen activity at its original home storage: the notebook's chest of drawers (chest_of_drawers_61), or the Nintendo's table (table_13)."),
        places=["side", "entry", "figurine_storage", "game_storage", "art_storage"],
        items=[("notebooks", "choice_or_original", "여행 중 그림일지를 쓸 A5 노트다. 선택되면 크레용이 함께 필요하다."),
               ("game", "choice_or_original", "노트 대신 선택할 수 있는 휴대형 닌텐도 3DS다."),
               ("bag", "entry", "보호자가 가져갈 여행 서류 가방이다."),
               ("lunch", "entry", "이번 기차여행의 도시락 가방이다."),
               ("shoe", "entry", "현관에 챙겨 둘 남은 운동화 한 짝이다."),
               ("crayons", "with_notebook", "그림일지를 선택했을 때에만 함께 가져갈 그리기 도구다.")],
        branches={"A": dict(selected="notebooks"), "B": dict(selected="game")},
        human=[("selected", "side"), ("lunch", "entry")], cue="human_release",
        cause="확인 탁자까지 실제 운반된 물건으로 활동 선택이 드러난다. 그림일지와 크레용의 동반 여부는 공동 목표에 명시된 용도 관계이며, 물리적으로 쓰거나 가방 속에 넣는 기능은 주장하지 않는다.",
        alternatives="가방·신발 운반은 선택한 활동 물건 운반과 어느 순서로도 수행할 수 있다. 미선택 활동과 크레용의 임시 이동은 최종 원위치 복구가 가능하다.",
    ),
]
