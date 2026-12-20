"""Frozen-backbone (Label-free / post-hoc CBM style) datasets: features of an ImageNet-pretrained ResNet-50
(torchvision IMAGENET1K_V1 weights, global-average-pooled, 2048-d), computed once; only the concept layer and
the head are trained on top. Concept labels are NOT computed from these features (they come from human
annotations or from CLIP ViT-B/32), so concept prediction is a genuine learning problem.

  c10lf   : CIFAR-10  images/splits/CLIP concepts (143) of data/cifar10.npz
  c100lf  : CIFAR-100 images/splits/CLIP concepts (892) of data/cifar100.npz
  cublf   : CUB images/splits of data/cub.npz, human class-level concepts (112, Koh et al.)
  cubclip : same images, Label-free CBM CUB concept set (370) labelled per image with CLIP ViT-B/32
            ("<concept>" vs "not <concept>", as for CIFAR) -> instance-level concepts
Features are stored as float16."""
import os
import sys, numpy as np, torch, torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dev = 'cuda'
torch.set_num_threads(8)
which = sys.argv[1:] or ['c10lf', 'c100lf', 'cublf', 'cubclip']

r50 = models.resnet50(weights=None)
r50.load_state_dict(torch.load(f'{ROOT}/weights/resnet50-11ad3fa6.pth'))
r50.fc = torch.nn.Identity()
r50 = r50.to(dev).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


@torch.no_grad()
def feats_uint8(x):  # CIFAR: uint8 [N,3,32,32] -> resize 224 (as in the CIFAR CBM pipeline) -> ResNet-50
    out = []
    for i in range(0, len(x), 250):
        b = torch.from_numpy(x[i:i + 250]).to(dev).float() / 255
        b = F.interpolate(b, size=(224, 224), mode='bilinear', align_corners=False, antialias=True)
        out.append(r50((b - MEAN) / STD).half().cpu())
    return torch.cat(out).numpy()


TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])


@torch.no_grad()
def feats_paths(paths):
    out = []
    for i in range(0, len(paths), 128):
        b = torch.stack([TF(Image.open(p).convert('RGB')) for p in paths[i:i + 128]]).to(dev)
        out.append(r50((b - MEAN) / STD).half().cpu())
    return torch.cat(out).numpy()


for name in which:
    if name in ('c10lf', 'c100lf'):
        src = np.load(f'{ROOT}/data/{"cifar10" if name == "c10lf" else "cifar100"}.npz')
        out = {'concept_names': src['concept_names']}
        for s in ('train', 'val', 'test'):
            out[s + '_f'] = feats_uint8(src[s + '_x']); out[s + '_c'] = src[s + '_c']; out[s + '_y'] = src[s + '_y']
    else:
        src = np.load(f'{ROOT}/data/cub.npz')
        out = {}
        F_ = {s: feats_paths(src[s + '_paths']) for s in ('train', 'val', 'test')}
        if name == 'cublf':
            out['concept_names'] = src['concept_names']
            for s in F_:
                out[s + '_f'] = F_[s]; out[s + '_c'] = src[s + '_c']; out[s + '_y'] = src[s + '_y']
        else:
            from transformers import CLIPProcessor, CLIPModel
            clip = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(dev).eval()
            proc = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
            concepts = [l.strip() for l in open(f'{ROOT}/raw/cub_filtered.txt') if l.strip()]
            with torch.no_grad():
                t = proc(text=concepts + ['not ' + c for c in concepts], return_tensors='pt', padding=True)
                temb = clip.get_text_features(**{k: v.to(dev) for k, v in t.items()})
                temb = temb / temb.norm(dim=-1, keepdim=True)
            out['concept_names'] = np.array(concepts)
            for s in F_:
                paths, labs = src[s + '_paths'], []
                with torch.no_grad():
                    for i in range(0, len(paths), 128):
                        pix = proc(images=[Image.open(p).convert('RGB') for p in paths[i:i + 128]], return_tensors='pt')['pixel_values'].to(dev)
                        e = clip.get_image_features(pixel_values=pix); e = e / e.norm(dim=-1, keepdim=True)
                        sim = (e @ temb.T).view(len(pix), 2, -1)
                        labs.append((sim[:, 0] > sim[:, 1]).cpu().numpy().astype(np.uint8))
                out[s + '_f'] = F_[s]; out[s + '_c'] = np.concatenate(labs); out[s + '_y'] = src[s + '_y']
    np.savez(f'{ROOT}/data/{name}.npz', **out)
    tr = out['train_c']
    print(name, {k: v.shape for k, v in out.items() if k.endswith('_f')}, 'C', tr.shape[1], 'pos rate %.3f' % tr.mean(),
          'distinct train patterns', len(np.unique(tr, axis=0)), flush=True)
