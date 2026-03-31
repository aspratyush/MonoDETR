import os
import logging
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def model_state_to_cpu(model_state):
    model_state_cpu = type(model_state)()  # ordered dict
    for key, val in model_state.items():
        model_state_cpu[key] = val.cpu()
    return model_state_cpu


def get_checkpoint_state(model=None, optimizer=None, epoch=None, best_result=None, best_epoch=None):
    optim_state = optimizer.state_dict() if optimizer is not None else None
    if model is not None:
        if isinstance(model, torch.nn.DataParallel):
            model_state = model_state_to_cpu(model.module.state_dict())
        else:
            model_state = model.state_dict()
    else:
        model_state = None

    return {'epoch': epoch, 'model_state': model_state, 'optimizer_state': optim_state, 'best_result': best_result, 'best_epoch': best_epoch}


def save_checkpoint(state, filename):
    filename = '{}.pth'.format(filename)
    torch.save(state, filename)


def load_checkpoint(model, optimizer, filename, map_location, logger=None):
    if os.path.isfile(filename):
        logger.info("==> Loading from checkpoint '{}'".format(filename))
        checkpoint = torch.load(filename, map_location)
        epoch = checkpoint.get('epoch', -1)
        best_result = checkpoint.get('best_result', 0.0)
        best_epoch = checkpoint.get('best_epoch', 0.0)
        if model is not None and checkpoint['model_state'] is not None:
            model.load_state_dict(checkpoint['model_state'])
        if optimizer is not None and checkpoint['optimizer_state'] is not None:
            optimizer.load_state_dict(checkpoint['optimizer_state'])
        logger.info("==> Done")
    else:
        raise FileNotFoundError

    return epoch, best_result, best_epoch


# --------------------------------------------------------------------------- #
# TorchScript / ONNX export                                                   #
# --------------------------------------------------------------------------- #

class _InferenceWrapper(nn.Module):
    """Thin wrapper that gives the model a clean (images, calibs, img_sizes)
    signature suitable for tracing.  Internally passes empty targets and
    dn_args=0 so the inference-only code path executes."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor, calibs: torch.Tensor,
                img_sizes: torch.Tensor):
        out = self.model(images, calibs, {}, img_sizes, dn_args=0)
        return out['pred_logits'], out['pred_boxes'], out['pred_depth']


def export_model(model: nn.Module, filename_stem: str,
                 input_hw: tuple = (384, 1280)) -> None:
    """Best-effort export of *model* to TorchScript (.pt) and ONNX (.onnx).

    ``filename_stem`` is the path without extension, e.g.
    ``outputs/monodetr/run/checkpoint_best``.

    Both exports use ``torch.jit.trace`` / ``torch.onnx.export`` with dummy
    inputs sized for KITTI (default 384 × 1280).  Failures are logged as
    warnings — they never crash training.
    """
    core = model.module if hasattr(model, 'module') else model
    device = next(core.parameters()).device

    wrapper = _InferenceWrapper(core)
    wrapper.eval()

    H, W = input_hw
    dummy_images    = torch.zeros(1, 3, H, W, device=device)
    dummy_calibs    = torch.zeros(1, 3, 4, device=device)
    dummy_img_sizes = torch.tensor([[W, H]], dtype=torch.float32, device=device)
    example_inputs  = (dummy_images, dummy_calibs, dummy_img_sizes)

    # ---- TorchScript (trace) ---- #
    ts_path = f'{filename_stem}.pt'
    try:
        with torch.no_grad():
            traced = torch.jit.trace(wrapper, example_inputs)
        traced.save(ts_path)
        logger.info('Exported TorchScript model → %s', ts_path)
    except Exception as exc:
        logger.warning('TorchScript export failed: %s', exc)

    # ---- ONNX ---- #
    onnx_path = f'{filename_stem}.onnx'
    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                example_inputs,
                onnx_path,
                opset_version=17,
                input_names=['images', 'calibs', 'img_sizes'],
                output_names=['pred_logits', 'pred_boxes', 'pred_depth'],
                dynamic_axes={
                    'images':      {0: 'batch'},
                    'calibs':      {0: 'batch'},
                    'img_sizes':   {0: 'batch'},
                    'pred_logits': {0: 'batch'},
                    'pred_boxes':  {0: 'batch'},
                    'pred_depth':  {0: 'batch'},
                },
            )
        logger.info('Exported ONNX model → %s', onnx_path)
    except Exception as exc:
        logger.warning('ONNX export failed: %s', exc)