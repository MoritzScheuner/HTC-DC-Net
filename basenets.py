import torch
from torch import nn
import torch.nn.functional as F
import wandb
from skimage import io
import os

from utils import compute_median


class BaseHeightPredictor(nn.Module):
    def __init__(self, cfgs=None):
        super(BaseHeightPredictor, self).__init__()
        self.test = cfgs.get("test", False)
        self.stats_file = os.path.join('data/split1+/stats.pkl')
    
    @staticmethod
    def _get_losses(cls, pred, gt):
        flag = gt["sup_mode"][:, None, None, None]
        if "mask" in gt:
            mask = gt["mask"] * flag + (~flag)
        else:
            mask = gt["ndsm"] > 0
        losses = {
            "mae": (F.l1_loss(pred["ndsm"], gt["ndsm"], reduction='none') * mask).sum() / mask.sum()
        }
        losses.update({"loss_total": sum(losses.values())})
        return losses

    def get_losses(self, pred, gt):
        return self._get_losses(self, pred, gt)

    @staticmethod
    def _get_metric_params(cls_or_self, pred, gt, num_bin: int = 101, interval: int = 5):
        """
        Robuste Default-Metriken ohne Pflicht-abhängigkeit von stats.pkl.
        """
        device = pred["ndsm"].device
        metric_params = {}

        # Grundmetrik über gültige Pixel (>0)
        ndsm_pred = pred["ndsm"]
        ndsm_gt = gt["ndsm"]
        valid = (ndsm_gt > 0).to(ndsm_pred.dtype)

        denom = valid.sum().clamp_min(1)
        diff = (ndsm_pred - ndsm_gt) * valid
        mae = diff.abs().sum() / denom
        rmse = torch.sqrt((diff ** 2).sum() / denom)

        metric_params.update({
            "sum": torch.tensor(ndsm_pred.numel(), device=device, dtype=ndsm_pred.dtype),  # <<< Fix: als Tensor speichern
            "ae": diff.abs().sum(),
            "se": (diff ** 2).sum(),
            "mae": mae.detach(),
            "rmse": rmse.detach(),
        })

        # Optional: versuche stats.pkl zu laden
        stats_file = getattr(cls_or_self, "stats_file", None)
        if stats_file is not None and os.path.exists(stats_file):
            try:
                _ = torch.load(stats_file, weights_only=False)
                metric_params["stats_loaded"] = True
            except Exception as e:
                metric_params["stats_loaded"] = False
                metric_params["stats_warning"] = str(e)
        else:
            metric_params["stats_loaded"] = False

        # Masken-Metriken
        if "mask" in gt:
            mask = gt["mask"].to(ndsm_pred.dtype)
            inv_mask = (1 - mask)

            metric_params.update({
                "sum_mask": mask.sum(),
                "sum_mask_inv": inv_mask.sum(),
                "ae_mask": (diff.abs() * mask).sum(),
                "ae_mask_inv": (diff.abs() * inv_mask).sum(),
                "se_mask": ((diff * mask) ** 2).sum(),
                "se_mask_inv": ((diff * inv_mask) ** 2).sum(),
            })

            try:
                if ndsm_gt.shape[0] == 1:
                    gt_vals = ndsm_gt.squeeze()[mask.squeeze() > 0]
                    pred_vals = ndsm_pred.squeeze()[mask.squeeze() > 0]
                    if gt_vals.numel() > 0 and pred_vals.numel() > 0:
                        gt_med = gt_vals.median()
                        pred_med = pred_vals.median()
                        ae_build = (pred_med - gt_med).abs()
                        se_build = (pred_med - gt_med) ** 2
                        metric_params.update({
                            "ae_building": ae_build,
                            "se_building": se_build,
                            "sum_per_building": torch.tensor(1, device=device),
                            "ae_per_building": ae_build,
                            "se_per_building": se_build,
                        })
            except Exception as e:
                metric_params["mask_warning"] = str(e)

        return metric_params

    def get_metric_params(self, pred, gt):
        return self._get_metric_params(self, pred, gt)

    @staticmethod
    def _evaluate(cls_or_self, eval_dict):
        def _to_tensor(x, ref):
            if torch.is_tensor(x):
                return x
            return torch.as_tensor(x, device=ref.device, dtype=ref.dtype)

        eval_res = {}
        ref = None
        for k in ("ae", "se"):
            if k in eval_dict and torch.is_tensor(eval_dict[k]):
                ref = eval_dict[k]
                break
        if ref is None:
            ref = torch.tensor(1.0)

        # Basis-Metriken
        if all(k in eval_dict for k in ("ae", "se", "sum")):
            denom_sum = _to_tensor(eval_dict["sum"], ref).clamp_min(1)
            eval_res["mae"] = _to_tensor(eval_dict["ae"], ref) / denom_sum
            eval_res["rmse"] = torch.sqrt(_to_tensor(eval_dict["se"], ref) / denom_sum)

        # Masken
        if all(k in eval_dict for k in ("ae_mask", "sum_mask")):
            denom = _to_tensor(eval_dict["sum_mask"], ref).clamp_min(1)
            eval_res["mae_mask"] = _to_tensor(eval_dict["ae_mask"], ref) / denom
        if all(k in eval_dict for k in ("ae_mask_inv", "sum_mask_inv")):
            denom = _to_tensor(eval_dict["sum_mask_inv"], ref).clamp_min(1)
            eval_res["mae_non_mask"] = _to_tensor(eval_dict["ae_mask_inv"], ref) / denom
        if all(k in eval_dict for k in ("se_mask", "sum_mask")):
            denom = _to_tensor(eval_dict["sum_mask"], ref).clamp_min(1)
            eval_res["rmse_mask"] = torch.sqrt(_to_tensor(eval_dict["se_mask"], ref) / denom)
        if all(k in eval_dict for k in ("se_mask_inv", "sum_mask_inv")):
            denom = _to_tensor(eval_dict["sum_mask_inv"], ref).clamp_min(1)
            eval_res["rmse_non_mask"] = torch.sqrt(_to_tensor(eval_dict["se_mask_inv"], ref) / denom)

        # Gebäude-Metriken
        if all(k in eval_dict for k in ("ae_building", "sum_mask")):
            denom = _to_tensor(eval_dict["sum_mask"], ref).clamp_min(1)
            eval_res["mae_building"] = _to_tensor(eval_dict["ae_building"], ref) / denom
        if all(k in eval_dict for k in ("se_building", "sum_mask")):
            denom = _to_tensor(eval_dict["sum_mask"], ref).clamp_min(1)
            eval_res["rmse_building"] = torch.sqrt(_to_tensor(eval_dict["se_building"], ref) / denom)

        if all(k in eval_dict for k in ("ae_per_building", "sum_per_building")):
            denom = _to_tensor(eval_dict["sum_per_building"], ref).clamp_min(1)
            eval_res["mae_per_building"] = _to_tensor(eval_dict["ae_per_building"], ref) / denom
        if all(k in eval_dict for k in ("se_per_building", "sum_per_building")):
            denom = _to_tensor(eval_dict["sum_per_building"], ref).clamp_min(1)
            eval_res["rmse_per_building"] = torch.sqrt(_to_tensor(eval_dict["se_per_building"], ref) / denom)

        if "per_building_bin_count" in eval_dict:
            eval_res["per_building_bin_count"] = eval_dict["per_building_bin_count"]
        if all(k in eval_dict for k in ("per_building_bin_se", "per_building_bin_count")):
            denom = _to_tensor(eval_dict["per_building_bin_count"], ref).clamp_min(1)
            eval_res["per_building_bin_rmse"] = torch.sqrt(_to_tensor(eval_dict["per_building_bin_se"], ref) / denom)

        return eval_res

    def evaluate(self, eval_dict):
        return self._evaluate(self, eval_dict)

    @staticmethod
    def _vis(cls, image, pred, gt, validation=False, image_idx=None, save=None):
        prefix = 'val/' if validation else 'train/'
        if save:
            vis_dir = os.path.join(save, 'ndsm')
            os.makedirs(vis_dir, exist_ok=True)
            filename = os.path.join(vis_dir, f"{image_idx[0]}_ndsm_pred.tif")
            io.imsave(filename, pred["ndsm"][0].cpu().numpy())
            return {}
        else:
            return {
                prefix + 'image': wandb.Image(image[0].cpu()),
                prefix + 'ndsm': {
                    'true': wandb.Image(gt['ndsm'][0].float().cpu().numpy()),
                    'pred': wandb.Image(pred['ndsm'][0].detach().float().cpu().numpy())
                }
            }

    def vis(self, image, pred, gt, validation=False, image_idx=None, save=None):
        return self._vis(self, image, pred, gt, validation, image_idx, save)

