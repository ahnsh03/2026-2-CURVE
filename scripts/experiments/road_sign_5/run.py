"""Front RGB road-sign pilot. Default check never creates an optimizer or writes weights."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from prepare import BATCH, DRAWS, EPOCHS, PARENT, PARENT_SHA, SEED, WEATHER, check, digest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'ros/src/data_collection/src')]
from camera_semantic_perception.geometry import letterbox_bgr
from data_collection.mask_baker import OFFICIAL_PALETTE_RGB, semantic_policy_masks
from twinlite_morai import (MaskedTwinLiteLoss, ROAD_MARKING_TASK, TwinLiteTaskSpec,
                            configure_twinlite_task, load_external_twinlite)

NAMES = ROAD_MARKING_TASK.class_names['road_marking'] + ('road_sign',)
TASK = TwinLiteTaskSpec('drivable_road_marking_5class', ROAD_MARKING_TASK.heads,
                        {**ROAD_MARKING_TASK.class_names, 'road_marking': NAMES})
POLICY_PATH = ROOT/'config/perception_target_policy_v3_actor_negative.json'
check(digest(POLICY_PATH) == '21521b2b87962bdfdc8c616221826616f4691431689088a2b33c960bb85f75e7',
      'unexpected base policy')
POLICY = json.loads(POLICY_PATH.read_text())
cv2.setNumThreads(1)


def decode(path, expected):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == expected, str(path))
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    check(bgr is not None and bgr.shape == (720,1280,3), str(path))
    return bgr


class Frames(Dataset):
    def __init__(self, root, plan, split):
        self.root = root
        with (plan/(split+'.jsonl')).open() as f:
            self.rows = [json.loads(line) for line in f]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        image, geo = letterbox_bgr(decode(self.root/r['rgb'], r['sha']))
        check(geo.pad_ltrb == (0,12,0,12), 'wrong letterbox')
        sem = decode(self.root/r['sem'], r['sem_sha'])[::2, ::2].copy()
        masks = semantic_policy_masks(sem, POLICY)
        marking = masks['road_marking']
        sign = np.all(sem == OFFICIAL_PALETTE_RGB['road_sign'][::-1], axis=2)
        check(int(sign.sum()) == r['px'] and not marking[sign].any()
              and masks['drivable'][sign].all(), r['sem'])
        marking[sign] = 4
        return image, masks['drivable'], marking, r['cell']


def build(init):
    net, _ = load_external_twinlite('medium')
    configure_twinlite_task(net, ROAD_MARKING_TASK)
    if init == 'transfer':
        path = ROOT/'models/perception'/PARENT/'checkpoint.pt'
        check(digest(path) == PARENT_SHA, 'wrong parent')
        state = torch.load(path, weights_only=True, map_location='cpu')
        net.load_state_dict(state['model_state_dict'], strict=True)
    old = net.out_ll
    new = type(old)(old.up_conv.deconv.in_channels, 5, last=True)
    if init == 'transfer':
        # Preserve all old logits. New feature must not feed the four old
        # outputs at initialization, including through the 5x5 channel mix.
        dst = new.state_dict()
        dst['conv2.conv.weight'][:4,4].zero_()
        for key, value in old.state_dict().items():
            dst[key][tuple(slice(0,n) for n in value.shape)].copy_(value)
        new.load_state_dict(dst)
    net.out_ll = new
    return net, old


def cropped(net, image):
    return tuple(z.float()[:,:,12:372] for z in net(image))


def objective(loss, pred, d, m):
    return loss(pred, dict(drivable=d, road_marking=m),
                torch.ones_like(m, dtype=torch.bool))['loss']


def verify(net, old, data, init, loss):
    # One substantial sign per weather, and two absent-sign controls.
    ix = [next(i for i,r in enumerate(data.rows) if r['cell']//24==w and r['px']>=100)
          for w in range(6)]
    ix += [i for i,r in enumerate(data.rows) if r['px']==0][:2]
    x,d,m,_ = next(iter(DataLoader(data, sampler=ix, batch_size=BATCH)))
    net.eval()
    features = []
    handle = net.out_ll.register_forward_pre_hook(lambda mod, arg: features.append(arg[0].detach()))
    pred = cropped(net, x)
    handle.remove()
    check(pred[1].shape == (BATCH,5,360,640), 'bad output shape')
    delta = None
    if init == 'transfer':
        with torch.no_grad():
            prior = old.eval()(features[0])[:,:,12:372]
            delta = (prior-pred[1][:,:4]).abs().max().item()
            torch.testing.assert_close(prior, pred[1][:,:4], atol=1e-4, rtol=1e-4)
    value = objective(loss, pred, d, m)
    value.backward()
    grad = net.out_ll.conv2.conv.weight.grad
    check(torch.isfinite(value) and torch.isfinite(grad).all() and grad[4].abs().sum()>0,
          'invalid road sign gradient')
    print(json.dumps(dict(init=init, frames=len(x), target_pixels=int((m==4).sum()),
                          old_logit_max_abs_delta=delta, finite_loss=True,
                          new_class_gradient=True, updates=0)))


def stats(cm):
    # Rows are true IDs, columns predicted IDs.
    tp = cm[4,4]
    def ratio(n,d):
        return float(n/d) if d else None
    def iou(ids):
        inter = cm[np.ix_(ids,ids)].sum()
        return ratio(inter,cm[ids].sum()+cm[:,ids].sum()-inter)
    return dict(road_sign_iou=iou([4]), precision=ratio(tp,cm[:,4].sum()),
                recall=ratio(tp,cm[4].sum()), lane_iou=iou([1,2]), stopline_iou=iou([3]))


@torch.no_grad()
def evaluate(net, loader, device):
    net.eval()
    cms = np.zeros((144,5,5),np.int64)
    for x,_,m,cell in loader:
        pred = cropped(net,x.to(device))[1].argmax(1).cpu().numpy()
        for truth,guess,c in zip(m.numpy(),pred,cell.tolist()):
            cms[c] += np.bincount((5*truth+guess).ravel(),minlength=25).reshape(5,5)
    weather = {w:stats(cm) for w,cm in zip(WEATHER,cms.reshape(6,24,5,5).sum(1))}
    valid = [s['road_sign_iou'] for s in weather.values() if s['road_sign_iou'] is not None]
    check(len(valid)==6, 'missing weather')
    return dict(weather_mean_sign_iou=sum(valid)/6, pooled=stats(cms.sum(0)),
                weather=weather, confusion_by_cell=cms.tolist())


def loader(dataset, workers, order=None):
    return DataLoader(dataset, sampler=order, batch_size=BATCH, num_workers=workers,
                      pin_memory=torch.cuda.is_available())


def fit(a, net, train, orders, loss, device):
    a.run.mkdir(parents=True,exist_ok=False)
    dev = loader(Frames(a.captures,a.plan,'dev'),a.workers)
    head = list(net.out_ll.parameters())
    body = [p for name,p in net.named_parameters() if not name.startswith('out_ll.')]
    rates = [3e-5 if a.init=='transfer' else 3e-4, 3e-4]
    opt = torch.optim.AdamW([{'params':body,'lr':rates[0]}, {'params':head,'lr':rates[1]}],
                            weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, orders.size//BATCH)
    meta = dict(init=a.init, parent=PARENT_SHA if a.init=='transfer' else None,
                seed=SEED, classes=NAMES, initial_lr=rates, plan=digest(a.plan/'plan.json'))
    (a.run/'config.json').write_text(json.dumps(meta,indent=2))
    best = -1
    for epoch, order in enumerate(orders,1):
        net.train()
        for step,(x,d,m,_) in enumerate(loader(train,a.workers,order.tolist()),1):
            opt.zero_grad(set_to_none=True)
            value = objective(loss, cropped(net,x.to(device)), d.to(device), m.to(device))
            check(torch.isfinite(value), 'non-finite loss')
            value.backward()
            opt.step()
            schedule.step()
            if step%200==0:
                print(epoch,step,value.item(),flush=True)
        metrics = evaluate(net,dev,device)
        (a.run/f'dev-{epoch}.json').write_text(json.dumps(metrics))
        score = metrics['weather_mean_sign_iou']
        print('dev', epoch, score, metrics['pooled'],flush=True)
        if score>best:
            best = score
            torch.save(dict(**meta, epoch=epoch, model_state_dict=net.state_dict()),a.run/'best.pt')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('plan',type=Path)
    parser.add_argument('captures',type=Path)
    parser.add_argument('--mode',choices=('check','train','test'),default='check')
    parser.add_argument('--init',choices=('transfer','scratch'),default='transfer')
    parser.add_argument('--run',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    a = parser.parse_args()
    if a.mode!='check' and not a.run:
        parser.error('--run is required for training and testing')
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    plan = json.loads((a.plan/'plan.json').read_text())
    check(plan['parent_sha']==PARENT_SHA and plan['batch']==BATCH and plan['seed']==SEED,'plan mismatch')
    for f,h in plan['sha256'].items():
        check(digest(a.plan/f)==h, f+' changed')
    orders = np.load(a.plan/'order.npy', allow_pickle=False)
    check(orders.shape==(EPOCHS,144*DRAWS), 'wrong budget')
    net, old = build(a.init)
    loss = MaskedTwinLiteLoss(task_spec=TASK)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if a.mode=='test':
        state = torch.load(a.run/'best.pt',weights_only=True,map_location='cpu')
        check(state['classes']==NAMES and state['plan']==digest(a.plan/'plan.json')
              and state['init']==a.init, 'wrong checkpoint')
        net.load_state_dict(state['model_state_dict'])
        results = evaluate(net.to(device),loader(Frames(a.captures,a.plan,'test'),a.workers),device)
        with (a.run/'test.json').open('x') as f:
            json.dump(results,f)
        print(results['pooled'])
        return
    train = Frames(a.captures,a.plan,'train')
    cells = np.array([r['cell'] for r in train.rows])
    check(np.array_equal(np.unique(orders),np.arange(len(train))), 'bad coverage')
    for epoch in orders:
        check(np.all(np.bincount(cells[epoch],minlength=144)==DRAWS), 'unbalanced')
    if a.mode=='check':
        verify(net,old,train,a.init,loss)
        return
    fit(a,net.to(device),train,orders,loss,device)


if __name__=='__main__':
    main()
