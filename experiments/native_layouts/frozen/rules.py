from . import base
class CellVerifier(base.CellVerifier):
    def check(self,before,state,name,was_applied,exhausted=None,**kwargs):
        from .verification import docking_witness
        verdict,reason,reward,facts=super().check(before,state,name,was_applied,exhausted,**kwargs)
        witness=docking_witness(before)
        facts['independent-docking-before-manipulation']=not (was_applied and name in ('pick','place')) or witness['docked']
        if not facts['independent-docking-before-manipulation']:
            verdict=reason='constraint_violation';reward=-1.
        return verdict,reason,reward,facts
