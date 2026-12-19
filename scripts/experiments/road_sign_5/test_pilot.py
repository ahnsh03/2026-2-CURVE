"""CPU checks for schedule, metrics and opt-in five-class loss."""
import unittest
from collections import Counter

import numpy as np
import torch

from prepare import DRAWS, plan
from run import MaskedTwinLiteLoss, ROAD_MARKING_TASK, TASK, objective, stats


class PilotTests(unittest.TestCase):
    def test_continuous_cycles(self):
        rows = [{'cell':c,'px':100} for c in range(144) for _ in range(61+c)]
        orders, _, _ = plan(rows)
        self.assertEqual(orders,plan(rows)[0])
        for order in orders:
            self.assertEqual(Counter(rows[i]['cell'] for i in order),dict.fromkeys(range(144),DRAWS))
        stream = [i for order in orders for i in order if rows[i]['cell']==143]
        self.assertEqual(len(set(stream[:204])),204)
        with self.assertRaises(ValueError):
            plan(rows[:-204])

    def test_iou(self):
        cm = np.zeros((5,5),dtype=int)
        self.assertIsNone(stats(cm)['road_sign_iou'])
        cm[4,4], cm[0,4], cm[4,0], cm[1,2] = 2,1,2,3
        result = stats(cm)
        self.assertEqual(result['road_sign_iou'],0.4)
        self.assertEqual(result['precision'],2/3)
        self.assertEqual(result['recall'],0.5)
        self.assertEqual(result['lane_iou'],1)

    def test_strict_legacy_default(self):
        pred = (torch.zeros(1,2,2,2),torch.zeros(1,5,2,2))
        y = torch.zeros(1,2,2,dtype=torch.long)
        with self.assertRaises(ValueError):
            objective(MaskedTwinLiteLoss(task_spec=ROAD_MARKING_TASK),pred,y,y)
        with self.assertRaises(ValueError):
            MaskedTwinLiteLoss(task_spec=TASK,road_marking_class_weights=[1]*4)
        loss = MaskedTwinLiteLoss(task_spec=TASK,road_marking_class_weights=[1]*5)
        self.assertTrue(torch.isfinite(objective(loss,pred,y,y+4)))
