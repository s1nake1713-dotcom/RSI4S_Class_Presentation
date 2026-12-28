"""Source isolation, numerical coherence and routing before any live model call."""
import unittest
from itertools import product

from experiments.correction.policy import (ARMS, LEVELS, GATES, choices, conflicts, models,
                                             source_cases, site)


class CorrectionDesign(unittest.TestCase):
    def test_sources(self):
        cases = source_cases()
        self.assertEqual(len(cases), 15)
        self.assertEqual(sum(len(c["sources"]) for c in cases), 26)
        self.assertEqual(sum(c["truth"] != "全对" for c in cases), 9)
        for c in cases:
            self.assertEqual(len(set(models(c))), 6)
            self.assertEqual(len(c["menu"]), 2)
            self.assertEqual(c["truth"], site(c["pred"],c["actual"]))
            self.assertFalse(set(c) & {"scores","checks","summary","arms"})
            self.assertTrue(all("overlap" in m for m in c["menu"]))

    def test_complete_grid(self):
        for focus, d, w, gate in product(("gain","region_2"),LEVELS,range(8),GATES):
            draft = dict(delta=float(d),worse=w,gate=gate)
            a, b = (choices(focus,draft,force) for force in (False,True))
            self.assertIn("原报",a)
            self.assertTrue(b)
            self.assertTrue(all(not conflicts(focus,f) for f in b.values()))
            if conflicts(focus,draft):
                self.assertEqual({k:v for k,v in a.items() if k != "原报"}, b)
            else:
                self.assertEqual(a, b)

    def test_thresholds(self):
        for f,d,w,g,bad in (("gain",-1,6,"通过",True), ("gain",-1,5,"通过",False),
                            ("region_2",10,7,"通过",False), ("region_2",15,6,"通过",True),
                            ("region_2",1,0,"拒绝",True), ("gain",0,7,"拒绝",True)):
            self.assertEqual(bool(conflicts(f,dict(delta=d,worse=w,gate=g))),bad)
