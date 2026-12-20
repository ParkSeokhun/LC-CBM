"""CIFAR-10/100 (argv[1]) with CLIP-inferred concepts, exactly as SCBM's datasets/create_dataset_cifar.py:
CLIP ViT-B/32, concept list = Label-free CBM <ds>_filtered.txt (143 / 892 concepts); concept_j = 1 iff the image is
more similar to "<concept>" than to "not <concept>". A fixed 10% of the official training set (seed 0) is held
out as validation set for model selection (SCBM used the test set as validation set)."""
import pickle, sys, numpy as np, torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = f'{ROOT}/raw'
DS = sys.argv[1] if len(sys.argv) > 1 else 'cifar10'
torch.set_num_threads(8)
concepts = [l.strip() for l in open(f'{R}/{DS}_filtered.txt') if l.strip()]
print('n concepts', len(concepts))
model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').cuda().eval()
proc = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')


def load(files):
    xs, ys = [], []
    for f in files:
        d = pickle.load(open(f'{R}/{"cifar-10-batches-py" if DS == "cifar10" else "cifar-100-python"}/{f}', 'rb'), encoding='bytes')
        xs.append(d[b'data'].reshape(-1, 3, 32, 32)); ys.append(np.array(d[b'labels' if DS == 'cifar10' else b'fine_labels']))
    return np.concatenate(xs), np.concatenate(ys)


with torch.no_grad():
    t = proc(text=concepts + ['not ' + c for c in concepts], return_tensors='pt', padding=True)
    temb = model.get_text_features(**{k: v.cuda() for k, v in t.items()})
    temb = temb / temb.norm(dim=-1, keepdim=True)


def label(x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            imgs = [Image.fromarray(im.transpose(1, 2, 0)) for im in x[i:i + 256]]
            pix = proc(images=imgs, return_tensors='pt')['pixel_values'].cuda()
            e = model.get_image_features(pixel_values=pix)
            e = e / e.norm(dim=-1, keepdim=True)
            s = (e @ temb.T).view(len(imgs), 2, -1)
            out.append((s[:, 0] > s[:, 1]).cpu().numpy().astype(np.uint8))
    return np.concatenate(out)


xtr, ytr = load([f'data_batch_{i}' for i in range(1, 6)] if DS == 'cifar10' else ['train'])
xte, yte = load(['test_batch'] if DS == 'cifar10' else ['test'])
ctr, cte = label(xtr), label(xte)
perm = np.random.RandomState(0).permutation(len(ytr)); nv = len(ytr) // 10
iv, it = perm[:nv], perm[nv:]
np.savez(f'{ROOT}/data/{DS}.npz', concept_names=np.array(concepts),
         train_x=xtr[it], train_y=ytr[it], train_c=ctr[it], val_x=xtr[iv], val_y=ytr[iv], val_c=ctr[iv],
         test_x=xte, test_y=yte, test_c=cte)
print('done', ctr.mean(), len(it), len(iv), len(yte), 'unique train patterns', len(np.unique(ctr, axis=0)))
