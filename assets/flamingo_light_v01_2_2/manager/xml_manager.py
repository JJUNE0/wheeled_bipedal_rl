import os

from envs.flamingo_light_p_v3.manager.xml_manager import XMLManager as BaseXMLManager


class XMLManager(BaseXMLManager):
    def __init__(self, config):
        super().__init__(
            config,
            env_dir=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
            model_filename="flamingo_light_v01_2_2.xml",
            applied_model_filename="applied_flamingo_light_v01_2_2.xml",
        )
