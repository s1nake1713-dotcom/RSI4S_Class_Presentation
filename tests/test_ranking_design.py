"""Pre-run checks. Standard library only."""
import unittest

from experiments.ranking.policy import (ARMS, gate, numeric, offered, register, select, source_cases)


class RankingDesign(unittest.TestCase):
    def test_fixed_source(self):
        cases = source_cases()
        self.assertEqual((len(cases),sum(c["truth"] != "全对" for c in cases)),(15,9))
        self.assertEqual(len(set(ARMS)),12)
        for c in cases:
            self.assertFalse(set(c) & {"arms","summary","checks","scores"})
            for a in ARMS:
                self.assertEqual(offered(c,a),c["menu"] if a[1]=="F" else c["menu"][::-1])

    def test_signed_gates(self):
        groups = {k:dict(delta_pct=10,worse=7) for k in "1234"}
        f = dict(refit=True,delta=-1.0001,sd=2,mae=1.5,groups=groups)
        self.assertEqual(gate(f),[])
        self.assertEqual(gate(dict(f,delta=-1)),["gain"])
        groups["2"] = dict(delta_pct=10.1,worse=5)
        self.assertEqual(gate(f),[])
        groups["1"] = dict(delta_pct=10.1,worse=6)
        self.assertEqual(gate(dict(f,delta=1,refit=False,mae=1.6)),["refit","gain","mae","region_1"])

    def test_stack_and_order(self):
        x = dict(delta="-2",sd="1",mae="0",refit="通过")
        y = {k+i:"0" for k in "dw" for i in "1234"}
        a = dict(x,**y)
        b = dict(a,w1="6",d1="13",delta="-9")
        menu = ["overlap+interface","loading+overlap"]
        both = register(menu,"I",a,b)
        def joint(keys):
            return {prefix+k:item[k] for prefix,item in zip(("a_","b_"),(a,b)) for k in keys}
        self.assertEqual(register(menu,"J",joint(x),joint(y)),both)
        sig = dict(loading=.12,interface=.10)
        for sequence in (both,dict(reversed(both.items()))):
            self.assertEqual(select("P",sequence,sig,menu[1]),menu[0])
            self.assertEqual(select("S",sequence,sig,menu[0]),menu[1])
            self.assertEqual(select("L",sequence,sig,menu[1]),menu[1])
        self.assertEqual(select("P",register(menu,"I",a,a),sig,menu[0]),menu[1])
        for k,v in (("sd","-1"),("a_d3","nan"),("b_w4","8"),("mae","inf")):
            with self.assertRaises(ValueError):
                numeric({k:v})
