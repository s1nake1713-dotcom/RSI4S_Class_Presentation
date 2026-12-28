"""Pre-inference tests for field isolation and ranker identity."""
import json
import unittest
from itertools import product
from experiments.ranking import policy as prior
from experiments.exposure.policy import (ARMS, EFFECTS, FACTORS, SCOPES, history_card, hypothesis,
                                          offered, register, select, source_cases)


class ExposureDesign(unittest.TestCase):
    def test_cohort_and_comparators(self):
        cases = source_cases()
        self.assertEqual(cases,prior.source_cases())
        self.assertEqual((len(cases),len(ARMS)),(15,24))
        self.assertIs(register,prior.register)
        self.assertIs(select,prior.select)
        for c in cases:
            for arm in ARMS:
                self.assertEqual(offered(c,arm),prior.offered(c,"I"+arm[1:]))
            self.assertFalse(set(c) & {"arms","checks","summary","scores"})

    def test_card_isolation(self):
        c = source_cases()[0]
        facts = dict(delta=-4.123456,sd=2.124,mae=0.0,refit=True,failures=["region_2"],
                     groups={k:dict(delta_pct=71.251,worse=7) for k in "1234"})
        for factor,scope,effect in product(FACTORS,SCOPES,EFFECTS):
            action = dict(factor=factor,scope=scope,effect=effect,basis="leave out 71.251")
            a,d,h,n = [history_card(m,c,facts,action) for m in "ADHN"]
            self.assertEqual(n,{})
            self.assertEqual(h,dict(revision=hypothesis(c,action)))
            self.assertEqual(a,dict(h,measured=facts))
            self.assertEqual(d["directions"],dict(delta="下降",mae="不变",failures=["region_2"],
                             groups={k:"上升" for k in "1234"}))
            self.assertNotIn("leave out",json.dumps([a,d,h,n]))
            self.assertNotRegex(json.dumps([d,h,n]),r"\d+\.\d+")
            self.assertEqual(history_card("H",c,{},action),h)
        with self.assertRaises(ValueError):
            hypothesis(c,dict(action,scope="全局 71.251"))
        with self.assertRaises(ValueError):
            history_card("X",c,facts,action)
