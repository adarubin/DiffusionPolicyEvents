"""Portable synthetic history checks: no private recorded sensor fixture required."""
import sys
import unittest
from pathlib import Path
import numpy as np

SOURCE=Path(__file__).resolve().parents[1]/'experiments/source_reference'
sys.path[:0]=[str(SOURCE/'window100_20261123'),str(SOURCE/'window200_20261125')]
from history100 import WindowHistory100,training_pair as pair100
from history200 import WindowHistory200,training_pair as pair200
from window100 import event_tensor_100
from window200 import event_tensor_200

class WindowContracts(unittest.TestCase):
    def test_online_offline_parity_across_acquisition_boundaries(self):
        events=np.array([[.01,3,4,1],[.05,4,5,-1],[.10,5,6,1],[.15,6,7,-1],[.2,7,8,1]],np.float32)
        for history_cls,pair in [(WindowHistory100,pair100),(WindowHistory200,pair200)]:
            h=history_cls();previous=np.float32(0.)
            for i in range(1,9):
                end=np.float32(i*.05)
                h.add(events[(events[:,0]>=previous)&(events[:,0]<end)])
                actual=h.windows(float(end));expected=pair(events,float(end))
                for a,b in zip(actual,expected):np.testing.assert_array_equal(a,b)
                previous=end

    def test_window_end_is_excluded_and_polarities_are_separate(self):
        events=np.array([[.01,3,4,1],[.06,3,4,1],[.09,8,2,-1],[.1,3,4,1]],np.float32)
        for encode in [event_tensor_100,event_tensor_200]:
            tensor=encode(events,.1)
            self.assertAlmostEqual(float(tensor[0,4,3]),float(np.log(3)),places=6)
            self.assertAlmostEqual(float(tensor[1,2,8]),float(np.log(2)),places=6)
            self.assertAlmostEqual(float(tensor[2,4,3]),float(np.exp(-(.1-.06)/.05)),places=6)

    def test_startup_does_not_fabricate_events(self):
        for history_cls in [WindowHistory100,WindowHistory200]:
            h=history_cls()
            for observation in h.windows(.05):self.assertEqual(np.count_nonzero(observation),0)

    def test_longer_window_retains_older_event_without_changing_decay(self):
        events=np.array([[.01,3,4,1]],np.float32)
        self.assertEqual(np.count_nonzero(event_tensor_100(events,.15)),0)
        longer=event_tensor_200(events,.15)
        self.assertGreater(float(longer[0,4,3]),0)
        self.assertAlmostEqual(float(longer[2,4,3]),float(np.exp(-(.15-.01)/.05)),places=6)

if __name__=='__main__':unittest.main()
