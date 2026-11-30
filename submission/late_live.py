"""Preserve the rule-based decision and spend remaining calls on new hypotheses."""
import json
from pathlib import Path
from controller import Controller,canonical
from live_agent import LiveAgent,completion

class LateLive(LiveAgent):
    def __init__(self,cfg):
        super().__init__(cfg);self.base_sql=None;self.early_query=None
    def rank(self,s,obs,schema,hints):
        return Controller.rank(self,s,obs,schema,hints)
    def act(self,obs):
        history=obs['history']
        schema=next((e['observation'] for e in history if e['tool']=='schema'),None)
        action=Controller.act(self,obs)
        if not schema:return action
        checks=[e for e in history if e['tool']=='check']
        passes=[e['sql'] for e in checks if e['observation'].get('matches_example')]
        if action['tool']=='submit' and self.base_sql is None:
            self.base_sql=action['sql']
        remaining=obs['remaining']
        explore_pass = self.base_sql in passes and self.config.get('live_choice',False) and not self.config.get('choice_only',False)
        if self.attempts==0 and remaining and (explore_pass or (not passes and (self.base_sql is not None or remaining<=self.config.get('reserve',2)))):
            sql=completion(obs,schema,0);self.attempts=1
            if sql:
                self.generated.append(canonical(sql))
                if canonical(sql) not in {canonical(e['sql']) for e in checks}:
                    return {'tool':'check','sql':sql}
        if self.base_sql is None and action['tool']!='submit':
            return action
        preferred=self.base_sql if self.base_sql in passes else action.get('sql')
        if passes and preferred not in passes:preferred=passes[0]
        if not preferred:return action
        decision={'tool':'submit','sql':preferred}
        if not self.config.get('live_choice') or not passes:return decision
        return self.choose(decision,obs,schema)

def create_agent(checkpoint=None):
    config=json.loads((Path(checkpoint) if checkpoint else Path(__file__).with_name('live_config.json')).read_text(encoding='utf8'))
    return LateLive(config)

