from envs.flamingo_light_p_v3.flamingo_light_p_v3 import FlamingoLightPV3
from envs.flamingo_light_v01_2_2.manager.xml_manager import XMLManager


class FlamingoLightV0122(FlamingoLightPV3):
    """Stair teacher and blind student, using their v01_2_2 training robot."""

    ENV_ID = "flamingo_light_v01_2_2"
    XML_MANAGER_CLASS = XMLManager
    HEIGHT_MAP_YAW_ONLY = True
