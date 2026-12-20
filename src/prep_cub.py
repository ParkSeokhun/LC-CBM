"""Koh et al. (2020) CUB preprocessing: class-level majority-voted attributes, keep attrs present in >=10 classes."""
import numpy as np, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = f'{ROOT}/raw/CUB_200_2011'
imgs = dict(l.split() for l in open(f'{R}/images.txt'))
split = {int(a): int(b) for a, b in (l.split() for l in open(f'{R}/train_test_split.txt'))}
cls = {int(a): int(b) - 1 for a, b in (l.split() for l in open(f'{R}/image_class_labels.txt'))}
N = len(imgs)
lab = np.zeros((N + 1, 312), np.int64); cert = np.zeros((N + 1, 312), np.int64)
for l in open(f'{R}/attributes/image_attribute_labels.txt'):
    it = l.split()
    i, a, p, c = int(it[0]), int(it[1]) - 1, int(it[2]), int(it[3])
    lab[i, a] = p; cert[i, a] = c
ids_train = np.array([i for i in range(1, N + 1) if split[i] == 1])
ids_test = np.array([i for i in range(1, N + 1) if split[i] == 0])
rng = np.random.RandomState(0)
perm = rng.permutation(len(ids_train)); nval = int(0.2 * len(ids_train))
ids_val, ids_tr = ids_train[perm[:nval]], ids_train[perm[nval:]]
cnt = np.zeros((200, 312, 2))
for i in ids_train:
    for a in range(312):
        if lab[i, a] == 0 and cert[i, a] == 1:  # not visible
            continue
        cnt[cls[i], a, lab[i, a]] += 1
mx = cnt.argmax(2); mn = cnt.argmin(2); mx[mn == mx] = 1
mask_ours = np.where(mx.sum(0) >= 10)[0]
# official 112 concept indices used by CBM/CEM/SCBM (0-indexed, from CEM repo cub_loader.SELECTED_CONCEPTS)
mask = np.array([1, 4, 6, 7, 10, 14, 15, 20, 21, 23, 25, 29, 30, 35, 36, 38, 40, 44, 45, 50, 51, 53, 54, 56, 57, 59, 63, 64, 69, 70, 72, 75, 80, 84, 90, 91, 93, 99, 101, 106, 110, 111, 116, 117, 119, 125, 126, 131, 132, 134, 145, 149, 151, 152, 153, 157, 158, 163, 164, 168, 172, 178, 179, 181, 183, 187, 188, 193, 194, 196, 198, 202, 203, 208, 209, 211, 212, 213, 218, 220, 221, 225, 235, 236, 238, 239, 240, 242, 243, 244, 249, 253, 254, 259, 260, 262, 268, 274, 277, 283, 289, 292, 293, 294, 298, 299, 304, 305, 308, 309, 310, 311])
print('overlap with our >=10 rule', len(set(mask) & set(mask_ours)), len(mask_ours))
print('n concepts', len(mask))
cls_attr = mx[:, mask]
names = [l.split()[1] for l in open(f'{ROOT}/raw/attributes.txt')]
out = {}
for nm, ids in [('train', ids_tr), ('val', ids_val), ('test', ids_test)]:
    y = np.array([cls[i] for i in ids])
    out[nm + '_paths'] = np.array([os.path.join(R, 'images', imgs[str(i)]) for i in ids])
    out[nm + '_y'] = y; out[nm + '_c'] = cls_attr[y].astype(np.uint8)
    print(nm, len(ids))
np.savez(f'{ROOT}/data/cub.npz', concept_names=np.array(names)[mask], class_attr=cls_attr, **out)

# ---- instance-level variant: raw per-image annotations for the same 112 concepts (not class majority-voted)
out_i = dict(out)
for nm, ids in [('train', ids_tr), ('val', ids_val), ('test', ids_test)]:
    out_i[nm + '_c'] = lab[ids][:, mask].astype(np.uint8)
    print(nm, 'instance-level concept agreement with class-level', (out_i[nm + '_c'] == out[nm + '_c']).mean())
np.savez(f'{ROOT}/data/cub_inst.npz', concept_names=np.array(names)[mask], class_attr=cls_attr, **out_i)
