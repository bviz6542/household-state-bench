"""V6 task settings over the unchanged five-ingredient v5 asset family.

No new meshes are authored here. The reused asset factory retains v5 geometry
provenance; the v6 task/run receipt must separately bind its changed workflow.
Importing this module does not import Habitat, construct a simulator or step it.
"""
from . import dinner_recipe_v5 as _v5

SCENARIO_ID = 'dinner_preparation_v6'
ASSET_SOURCE_SCENARIO_ID = _v5.SCENARIO_ID
INGREDIENT_IDS = _v5.INGREDIENT_IDS
TABLE_SETTING_IDS = _v5.TABLE_SETTING_IDS
FINAL_DINING_IDS = _v5.FINAL_DINING_IDS
LABELS = dict(_v5.LABELS)
TEMPLATE_KEYS = dict(_v5.TEMPLATE_KEYS)
INGREDIENT_OFFSETS = dict(_v5.INGREDIENT_OFFSETS)
COLLISION_MARGIN_M = _v5.COLLISION_MARGIN_M
ASSET_TERMS = _v5.ASSET_TERMS
WASH_SECONDS, CHOP_SECONDS = _v5.WASH_SECONDS, _v5.CHOP_SECONDS
STIR_AFTER_EACH_ADD_SECONDS = 4.
EXPECTED_INTERMEDIATE_STIR_COUNT = len(INGREDIENT_IDS)
TOTAL_INTERMEDIATE_STIR_SECONDS = EXPECTED_INTERMEDIATE_STIR_COUNT * STIR_AFTER_EACH_ADD_SECONDS
FINAL_COOK_SECONDS = COOK_SECONDS = 25.
REQUIRE_HUMAN_STIR = True
HUMAN_CAN_SUPPLY_INGREDIENTS = True
CHOP_USES_TOOL_GRASP = True

# Reuse the actual generator unchanged: generated receipts truthfully identify
# their v5 source assets, rather than claiming newly authored v6 meshes.
create_v5_extra_ingredients = _v5.create_v5_extra_ingredients
create_v6_extra_ingredients = _v5.create_v5_extra_ingredients
write_v5_extra_ingredient_assets = _v5.write_v5_extra_ingredient_assets
procedural_food_geometry = _v5.procedural_food_geometry
