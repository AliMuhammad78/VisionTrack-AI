import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from virtual_gate import GateCounter

class TestGateCounter(unittest.TestCase):
    def setUp(self):
        self.c=GateCounter(((0,80),(100,80)),((0,40),(100,40)),30)
    def path(self,points,start=0,tid=1):
        return [e for i,p in enumerate(points,start) for e in self.c.update(tid,p,i)]
    def test_repeat(self):
        self.assertEqual(self.path([(50,100),(50,60),(50,20),(50,60),(50,100),(50,20)]),['ENTRY','EXIT','ENTRY'])
    def test_turnback(self):
        self.assertEqual(self.path([(50,100),(50,60),(50,100),(50,60),(50,20)]),['ENTRY'])
    def test_first_seen_between(self):
        self.assertEqual(self.path([(50,60),(50,20)]),[])
    def test_missing(self):
        self.path([(50,100),(50,60)])
        self.assertEqual(self.path([(50,20)],start=30),[])
    def test_outside_segments(self):
        self.assertEqual(self.path([(150,100),(150,20)]),[])
    def test_reversed_endpoints(self):
        self.c=GateCounter(((100,80),(0,80)),((0,40),(100,40)),30)
        self.assertEqual(self.path([(50,100),(50,20),(50,100)]),['ENTRY','EXIT'])
    def test_timeout(self):
        self.c=GateCounter(((0,80),(100,80)),((0,40),(100,40)),30,max_gate_seconds=0.1)
        self.assertEqual(self.path([(50,100),(50,60),(50,60),(50,60),(50,60),(50,60),(50,20)]),[])

if __name__=='__main__': unittest.main()
