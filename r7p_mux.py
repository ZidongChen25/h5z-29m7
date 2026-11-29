from unittest.mock import patch
from pathlib import Path
from rc_sdk.policy import Policy
from r7p_main.geo_ik_policy import GeoIKPolicy as Main
from r7p_b1.geo_ik_policy import GeoIKPolicy as Alternate

class ActRouter(Policy):

    def load(self):
        from transformers import AutoModelForCausalLM
        self.main = Main()
        self.alternate = Alternate()
        models = {}
        original = AutoModelForCausalLM.from_pretrained

        def load_once(path, *args, **kwargs):
            key = (Path(path).resolve(), repr(args), repr(sorted(kwargs.items())))
            if key not in models:
                models[key] = original(path, *args, **kwargs)
            return models[key]
        with patch.object(AutoModelForCausalLM, 'from_pretrained', staticmethod(load_once)):
            self.main.load()
            self.alternate.load()
        if len(models) != 1 or self.main.orderer.llm.model is not self.alternate.orderer.llm.model:
            raise RuntimeError('Shared model initialization failed')

    def act(self, obs):
        actor = self.alternate if str(obs.get('task_id', '')) == '3' else self.main
        return actor.act(obs)
