"""Menu reversal, frozen cases and strict numerical checks before inference."""
import unittest
from experiments.grounding.policy import (ARMS, citation_fields, citation_targets, citations_ok,
                                          offered, source_cases)


class GroundingDesign(unittest.TestCase):
    def test_counterbalance(self):
        cases = source_cases()
        self.assertEqual((len(cases), sum(c["truth"] != "全对" for c in cases)), (15,9))
        for c in cases:
            self.assertFalse(set(c) & {"arms","checks","scores","summary"})
            menu = c["menu"].copy()
            self.assertEqual([offered(c,a) for a in ARMS], [menu,menu,menu[::-1],menu[::-1]])
            self.assertEqual(c["menu"], menu)
            self.assertEqual(len(set(menu)), 2)
            self.assertNotIn(c["model"], menu)
            self.assertNotIn(c["fixed"], menu)
        with self.assertRaises(ValueError):
            offered(c,"F2")

    def test_numeric_citations(self):
        c = dict(pred=dict(conditions={"region_2":"消失","gain":"仍在"}), model="old",
                 checks={"old":{"evidence":dict(mean=-1.2,sd=4,groups={"2":dict(drift=.18,worse=7)})}})
        target = citation_targets(c)
        self.assertEqual(target.keys(), citation_fields(c).keys())
        self.assertEqual(target, dict(cite_region_2_value=18, cite_region_2_threshold=10,
                                      cite_region_2_worse=7, cite_region_2_min=6,
                                      cite_gain_value=-1.2, cite_gain_threshold=2))
        values = {k:str(v) for k,v in target.items()}
        self.assertTrue(citations_ok(c,dict(citations=values)))
        self.assertIsNone(citations_ok(c,dict(citations={})))
        for k,v in (("region_2_min","6.001"),("region_2_worse","6"),("gain_value","1.2"),
                    ("gain_threshold","4"),("region_2_value","18%"),("gain_threshold","nan"),
                    ("region_2_threshold","inf"),("region_2_value","18.02")):
            self.assertFalse(citations_ok(c,dict(citations={**values,"cite_"+k:v})))
        self.assertTrue(citations_ok(c,dict(citations=dict(values,cite_region_2_value="17.991"))))
        del values["cite_region_2_min"]
        self.assertFalse(citations_ok(c,dict(citations=values)))
