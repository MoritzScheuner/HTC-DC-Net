import os
import cv2
import torch
import torchvision.transforms as tfs
import torch.utils.data
import numpy as np
from skimage import io
import pickle
import inspect

def get_train_val_dataloaders(cfgs):
    use_vis = cfgs.get("use_vis", False)  # <— NEU: Default False
    batch_size = cfgs.get('batch_size', 8)
    num_workers = cfgs.get('num_workers', 4)
    image_size = cfgs.get('image_size', 256)
    crop = cfgs.get('crop', None)
    use_mask = cfgs.get('use_mask', False)
    normalize = cfgs.get('normalize', True)


    data_dir = cfgs.get('data_dir', 'data/gbh/')
    data_split_dirs = cfgs.get('data_split_dirs', "data/split1+/")
    if isinstance(data_split_dirs, str):
        data_split_dirs = [data_split_dirs]

    data_train = {os.path.basename(data_split_dir): os.path.join(data_split_dir, 'train.txt') for data_split_dir in data_split_dirs}
    data_val = {os.path.basename(data_split_dir): os.path.join(data_split_dir, 'val.txt') for data_split_dir in data_split_dirs}
    image_paths = get_image_list(data_dir, list(data_train.values())+list(data_val.values()), False, use_vis)
    # Falls get_image_list nur 3 Parameter erwartet:
    # image_paths = get_image_list(data_dir, list(data_train.values())+list(data_val.values()), False)
    if not os.path.exists(os.path.join(data_dir, 'image_stats.pickle')):
        online_get_image_stats(data_dir, image_paths)

    ndsm_paths = get_image_list(data_dir, list(data_train.values())+list(data_val.values()), True)
    if not os.path.exists(os.path.join(data_dir, 'ndsm_stats.pickle')):
        online_get_ndsm_stats(data_dir, ndsm_paths)
    overfit = cfgs.get('overfit', False)

    train_loader = val_loader = None
    get_loader = lambda **kargs: get_tri_image_loader(**kargs, data_dir=data_dir, use_mask=use_mask, num_workers=num_workers, image_size=image_size, crop=crop, normalize=normalize, overfit=overfit)

    assert os.path.isdir(data_dir), "Data directory does not exist: %s" %data_dir
    print(f"Loading training data from {data_train}")
    train_loader = get_loader(data_split=data_train, is_validation=False, batch_size=batch_size)
    print(f"Loading validation data from {data_val}")
    if overfit:
        val_loader = train_loader
    else:
        val_loader = get_loader(data_split=data_val, is_validation=True, batch_size=batch_size)

    return train_loader, val_loader

def get_test_dataloaders(cfgs):
    num_workers = cfgs.get('num_workers', 4)
    image_size = cfgs.get('image_size', 256)
    crop = cfgs.get('crop', None)
    normalize = cfgs.get('normalize', True)
    use_mask = cfgs.get('test_use_mask', True)

    data_dir = cfgs.get('data_dir', 'data/gbh/')
    data_split_dirs = cfgs.get('test_data_split_dirs', ["data/SAO+", "data/MUC+", "data/GUA+", "data/split1+"])
    if isinstance(data_split_dirs, str):
        data_split_dirs = [data_split_dirs]
    data_test = {os.path.basename(data_split_dir): os.path.join(data_split_dir, 'test.txt') for data_split_dir in data_split_dirs}

    test_loader = {}
    get_loader = lambda **kargs: get_tri_image_loader(**kargs, data_dir=data_dir, use_mask=use_mask, num_workers=num_workers, image_size=image_size, crop=crop, normalize=normalize)

    assert os.path.isdir(data_dir), "Data directory does not exist: %s" %data_dir
    print(f"Loading testing data from {data_test}")
    for name, data in data_test.items():
        test_loader.update({name: get_loader(data_split={name: data}, is_validation=True, batch_size=1)})

    return test_loader

def compute_stats_per_image(mask, ndsm, res):
    connected_components = cv2.connectedComponentsWithStats(mask, 4, cv2.CV_8U)
    num_instances = connected_components[0]
    instances = connected_components[1]

    for i in range(num_instances):
        m = (instances == i+1).astype(np.uint8)
        if m.max()<1:
            continue
        h_gt = np.median(ndsm[m>0])
        size = m.sum()
        if size in res:
            res[size].append(h_gt)
        else:
            res.update({size: [h_gt]})
    return res

def online_get_image_stats(data_dir, image_paths):
    sum_x = np.zeros(3)
    sum_x2 = np.zeros(3)
    sum_size = 0
    for image_path in image_paths:
        img = io.imread(image_path).astype(int).reshape(-1,3)
        sum_x += img.sum(axis=0)
        sum_x2 += (img*img).sum(axis=0)
        sum_size += img[:, 0].size
    mean = sum_x / sum_size
    std = list(np.sqrt(sum_x2/sum_size - mean*mean))
    mean = list(mean)
    torch.save([mean, std], os.path.join(data_dir, 'image_stats.pickle'))
    return mean, std

def online_get_ndsm_stats(data_dir, image_paths):
    sum_x = 0
    sum_x2 = 0
    sum_size = 0
    minh = 0
    maxh = 0
    for image_path in image_paths:
        img = io.imread(image_path).flatten()
        img = np.nan_to_num(img)
        sum_x += img.sum()
        sum_x2 += (img**2).sum()
        sum_size += img.size
        minh = img.min() if img.min()<minh else minh
        maxh = img.max() if img.max()>maxh else maxh
    minh = 0 if minh < 0 else minh
    mean = sum_x / sum_size
    std = np.sqrt(sum_x2/sum_size - mean**2)
    
    count = np.zeros(int(np.ceil(maxh)))
    for image_path in image_paths:
        img = io.imread(image_path).flatten()
        img = np.nan_to_num(img)
        img = np.clip(np.floor(img), a_min=0, a_max=None).astype(np.int)
        res = np.bincount(img)
        count[:res.size] += res
        
    torch.save([mean, std, minh, maxh, count], os.path.join(data_dir, 'ndsm_stats.pickle'))
    return mean, std, minh, maxh, count

class GBHDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, data_mode, image_size=256, use_mask=False, crop=None, hflip=False,
                 normalize=True, is_validation=False, overfit=False, **kwargs):
        super(GBHDataset, self).__init__()
        self.root = data_dir
        self.paths = make_gbh_dataset(data_dir, data_mode, overfit)
        self.size = len(self.paths)
        self.image_size = image_size
        self.crop = crop
        self.hflip = hflip
        self.normalize = normalize
        self.use_mask = use_mask
        self.is_validation = is_validation

        # optionale Flags mit Defaults, damit transform() sicher ist
        self.rcnn = kwargs.get("rcnn", False)
        self.multitask = kwargs.get("multitask", False)
        self.use_vis = kwargs.get("use_vis", False)
        self.ordinal = kwargs.get("ordinal", False)
        self.prototype = kwargs.get("prototype", False)

        # Bild-Statistik (Mean/Std) laden
        image_stats_file = os.path.join(data_dir, 'image_stats.pickle')
        self.mean, self.std = torch.load(image_stats_file)

    def transform_ndsm(self, img):
        img_shifted = np.log(img - self.ndsm_min + 1)
        cls = np.floor(img_shifted / self.slope * self.num_classes)
        return cls

    def get_normal(self, ndsm):
        zx = cv2.Sobel(ndsm, cv2.CV_32F, 1, 0, ksize=5)
        zy = cv2.Sobel(ndsm, cv2.CV_32F, 0, 1, ksize=5)
        norm_tile = np.stack((-zx, -zy, np.ones_like(ndsm)))
        n = np.linalg.norm(norm_tile, axis=0)
        norm_tile /= n + 1e-12  # numerische Stabilität
        return norm_tile

    def transform(self, img: torch.Tensor) -> torch.Tensor:
        # img erwartet als Tensor [C,H,W] (float32)
        if self.crop:
            if isinstance(self.crop, int):
                img = tfs.CenterCrop(self.crop)(img)
            else:
                assert len(self.crop) == 4, 'Crop size must be int (center) oder [y0,x0,h,w]'
                # torchvision erwartet PIL/Tensor in [C,H,W]; crop(y, x, h, w)
                img = tfs.functional.crop(img, *self.crop)

        if not self.rcnn:
            # Resize auf quadratisches Trainingsformat
            img = tfs.functional.resize(img, (self.image_size, self.image_size))

        if self.hflip:
            img = tfs.functional.hflip(img)

        if self.normalize:
            # self.mean/std müssen Sequenzen in Kanalreihenfolge sein (z.B. 3 Werte)
            img = tfs.functional.normalize(img, self.mean, self.std)

        return img

    def __getitem__(self, index):
        image_path, ndsm_path, mask_path = self.paths[index]
        file_idx = os.path.basename(image_path).split('_IMG')[0]

        # Bild laden -> [H,W,C] float32 -> [C,H,W] Tensor
        img_np = io.imread(image_path).astype(np.float32)
        if img_np.ndim == 2:
            img_np = np.expand_dims(img_np, -1)  # graustufig -> [H,W,1]
        img_np = np.transpose(img_np, (2, 0, 1))  # -> [C,H,W]
        image = torch.from_numpy(img_np)

        # nDSM laden und säubern
        ndsm = io.imread(ndsm_path).astype(np.float32)
        NODATA = -3.4028234663852886e+38
        ndsm[~np.isfinite(ndsm)] = 0.0
        ndsm[ndsm == NODATA] = 0.0
        ndsm = np.clip(ndsm, 0.0, None)
        gt_dict = {"ndsm": torch.from_numpy(ndsm)[None, :, :]}  # [1,H,W]

        # optional: Maske
        if self.use_mask and mask_path is not None and os.path.exists(mask_path):
            mask = (io.imread(mask_path).astype(np.float32) > 0).astype(np.float32)
            gt_dict.update({"mask": torch.from_numpy(mask)[None, :, :]})

        return file_idx, self.transform(image), gt_dict

    def __len__(self):
        return self.size

    def name(self):
        return 'GBHDataset'

## multiple image dataset with every subfolder in the data_dir ##
def make_gbh_dataset(dir, mode, overfit=False):
    folder_name = ['image', 'ndsm', 'mask']
    file_suffix = ['_IMG.tif', '_AGL.tif', '_BLG.tif']

    images = []
    with open(mode, 'r') as f:
        lines = f.readlines()
        if overfit:
            lines = lines[:2]
        for line in lines:
            image = []
            line = line.rstrip()
            for folder, suffix in zip(folder_name, file_suffix):
                image.append(os.path.join(dir, folder, line+suffix))
            images.append(image)
    return images

def get_image_list(dir, mode, ndsm=False, vis=False):
    images = []
    for m in mode:
        with open(m, 'r') as f:
            lines = f.readlines()
            for line in lines:
                line = line.rstrip()
                if ndsm:
                    images.append(os.path.join(dir, 'ndsm', line+'_AGL.tif'))
                elif vis:
                    images.append(os.path.join(dir, 'visualization', line+'_VIS.tif'))
                else:
                    images.append(os.path.join(dir, 'image', line+'_IMG.tif'))
    return images

def get_tri_image_loader(
    data_dir, data_split, is_validation=False, batch_size=8, num_workers=4,
    image_size=256, crop=None, normalize=True, use_mask=False, overfit=False,
    rcnn=False, multitask=False, collate_fn=None, ordinal=False, num_classes=1000, sup_mode=None,
    tasks=[True, False], use_vis=False, extended=False, noise=False, prototype=False, drop_last=False
):
    datasets = []
    dataset_class = GBHDataset

    # tasks-Länge an splits anpassen
    if sup_mode is None:
        sup_mode = [False] * len(data_split)
    if not isinstance(tasks, (list, tuple)) or len(tasks) != len(data_split):
        tasks = [True] * len(data_split)

    # Signatur des Dataset-Konstruktors lesen
    sig = inspect.signature(dataset_class.__init__)
    allowed = set(sig.parameters.keys())

    for ds, sm, task in zip(data_split.values(), sup_mode, tasks):
        # alle potentiellen kwargs an einer Stelle sammeln
        base_kwargs = dict(
            image_size=image_size, crop=crop, normalize=normalize,
            use_mask=use_mask,
            is_validation=is_validation, overfit=overfit,
            rcnn=rcnn, multitask=multitask, ordinal=ordinal, num_classes=num_classes,
            sup_mode=sm, is_h=task, use_vis=use_vis,
            noise=noise, prototype=prototype
        )
        # nur erlaubte Parameter durchlassen
        filtered = {k: v for k, v in base_kwargs.items() if k in allowed}

        datasets.append(dataset_class(data_dir, ds, **filtered))

    dataset = torch.utils.data.ConcatDataset(datasets)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=not is_validation,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=drop_last
    )
    return loader


