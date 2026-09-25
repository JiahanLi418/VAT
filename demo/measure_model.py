#!/usr/bin/env python3
# encoding: utf-8
"""
标准模型测量脚本：Params / GFLOPs / FPS

- Params: 直接统计 model.parameters()
- GFLOPs: 使用 thop.profile，构造符合 fastreid 模型接口的 dict 输入
- FPS: 使用 CUDA Event 计时，基于真实数据集 DataLoader 进行推理

用法示例:
  CUDA_VISIBLE_DEVICES=0 python demo/measure_model.py \
      --config-file ./configs/CARGO/visa.yml \
      --batch-size 32 \
      --num-warmup 50 \
      --num-iter 500 \
      --amp \
      MODEL.WEIGHTS ./logs/CARGO/ViSA/model_best.pth
"""

import argparse
import logging
import sys

import torch
import tqdm

sys.path.append('.')

from fastreid.config import get_cfg
from fastreid.data import build_reid_test_loader
from fastreid.engine import DefaultTrainer
from fastreid.utils.checkpoint import Checkpointer
from fastreid.utils.logger import setup_logger

setup_logger(name="fastreid")
logger = logging.getLogger('fastreid.measure')


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------

def get_parser():
    parser = argparse.ArgumentParser(description="模型测量: Params / GFLOPs / FPS")
    parser.add_argument("--config-file", required=True, metavar="FILE",
                        help="YAML 配置文件路径")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="推理 batch size（默认32）")
    parser.add_argument("--num-warmup", type=int, default=50,
                        help="FPS 预热迭代次数")
    parser.add_argument("--num-iter", type=int, default=500,
                        help="FPS 测量迭代次数")
    parser.add_argument("--amp", action="store_true",
                        help="启用 FP16 (AMP) 推理")
    parser.add_argument("--dataset-name", default=None,
                        help="测试数据集名称（默认使用配置中第一个）")
    parser.add_argument("--gpu", type=int, default=None,
                        help="指定 GPU 编号")
    parser.add_argument("opts", nargs=argparse.REMAINDER, default=[],
                        help="覆盖 YAML 配置项，例如 MODEL.WEIGHTS /path/to/weights.pth")
    return parser


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def setup_cfg(args):
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.defrost()
    cfg.MODEL.BACKBONE.PRETRAIN = False
    cfg.TEST.IMS_PER_BATCH = args.batch_size  # DataLoader 用这个决定 batch size
    if args.gpu is not None:
        cfg.MODEL.DEVICE = f"cuda:{args.gpu}"
    cfg.freeze()
    return cfg


# ---------------------------------------------------------------------------
# Params
# ---------------------------------------------------------------------------

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def fmt_params(num):
    if num >= 1e9:
        return f"{num / 1e9:.2f} B ({num:,})"
    if num >= 1e6:
        return f"{num / 1e6:.2f} M ({num:,})"
    return f"{num:,}"


# ---------------------------------------------------------------------------
# GFLOPs (thop)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_gflops(model, input_shape, device):
    """使用 thop 计算 GFLOPs。"""
    from thop import profile

    bs, c, h, w = input_shape

    dummy_images = torch.randn(bs, c, h, w, device=device)
    dummy_camids = torch.zeros(bs, dtype=torch.long, device=device)
    dummy_viewids = ['Aerial'] * bs

    inputs = {
        "images": dummy_images,
        "camids": dummy_camids,
        "viewids": dummy_viewids,
    }

    macs, _ = profile(model, inputs=(inputs,), verbose=False)
    return macs / 1e9


# ---------------------------------------------------------------------------
# FPS (real data, 纯 GPU 推理时间)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def measure_fps(model, data_loader, warmup=50, iters=500, amp=False):
    """
    测量纯 GPU 推理 FPS。

    计时协议:
      - DataLoader 取数据、.to(device) 拷贝均在 CUDA Event 计时窗口之外
      - 仅对 model(inputs) 做 GPU 计时（per-iteration，累加）
      - pre-fetch: 在推理当前 batch 之前预先取下一批数据
    """
    device = model.device
    data_iter = iter(data_loader)

    def _next_batch():
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(data_loader)
            return next(data_iter)

    # ---- warmup (不计时) ----
    logger.info(f"Warming up ({warmup} iters)...")
    for _ in tqdm.tqdm(range(warmup), desc="Warmup"):
        batch = _next_batch()
        images = batch["images"].to(device)
        camids = batch["camids"].to(device)
        viewids = batch["viewids"]
        inputs = {"images": images, "camids": camids, "viewids": viewids}
        with torch.cuda.amp.autocast(enabled=amp):
            _ = model(inputs)
    torch.cuda.synchronize()

    # ---- pre-fetch 第一批 ----
    batch = _next_batch()
    images = batch["images"].to(device)
    camids = batch["camids"].to(device)
    viewids = batch["viewids"]
    first_bs = images.shape[0]

    # ---- 正式测量：per-iteration CUDA Event，仅计时 model forward ----
    logger.info(f"Measuring FPS ({iters} iters, bs={first_bs})...")
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)

    total_ms = 0.0
    for _ in tqdm.tqdm(range(iters), desc="FPS"):
        inputs = {"images": images, "camids": camids, "viewids": viewids}

        # ---- 预取下一批（CPU I/O，与 GPU 推理并行） ----
        next_batch = _next_batch()

        # ---- 纯 GPU 推理计时 ----
        starter.record()
        with torch.cuda.amp.autocast(enabled=amp):
            _ = model(inputs)
        ender.record()
        torch.cuda.synchronize()
        total_ms += starter.elapsed_time(ender)

        # ---- 下一批搬运到 GPU（在计时窗口外） ----
        images = next_batch["images"].to(device)
        camids = next_batch["camids"].to(device)
        viewids = next_batch["viewids"]

    avg_latency_ms = total_ms / iters
    fps = first_bs * iters / (total_ms / 1000.0)

    return fps, avg_latency_ms, first_bs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = get_parser().parse_args()

    torch.backends.cudnn.benchmark = True

    # ---- Config ----
    cfg = setup_cfg(args)
    logger.info(f"Config: {args.config_file}")
    logger.info(f"Meta  Architecture: {cfg.MODEL.META_ARCHITECTURE}")
    logger.info(f"Backbone: {cfg.MODEL.BACKBONE.NAME}")

    # ---- Build Model ----
    logger.info("Building model...")
    model = DefaultTrainer.build_model(cfg)
    model.eval()

    if cfg.MODEL.WEIGHTS:
        logger.info(f"Loading weights: {cfg.MODEL.WEIGHTS}")
        Checkpointer(model).load(cfg.MODEL.WEIGHTS)
    else:
        logger.warning("No MODEL.WEIGHTS specified, using randomly initialized model!")

    dev = model.device
    logger.info(f"Device: {dev}")

    # ---- Input shape ----
    h, w = cfg.INPUT.SIZE_TEST
    input_shape = (args.batch_size, 3, h, w)

    # ---- DataLoader ----
    dataset_name = args.dataset_name or cfg.DATASETS.TESTS[0]
    logger.info(f"Building test DataLoader: {dataset_name}")
    test_loader, num_query = build_reid_test_loader(cfg, dataset_name=dataset_name)
    logger.info(f"  Dataset size: {len(test_loader.dataset)}, queries: {num_query}")
    logger.info(f"  Batch size: {test_loader.batch_size}")

    # ═══════════════════════════════════════════════════════════════════
    # 1. Params
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 55)
    print("  1. Params (参数)")
    print("=" * 55)
    total_p, trainable_p = count_params(model)
    print(f"  Total     : {fmt_params(total_p)}")
    print(f"  Trainable : {fmt_params(trainable_p)}")

    # ═══════════════════════════════════════════════════════════════════
    # 2. GFLOPs
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 55)
    print("  2. GFLOPs (计算量)")
    print("=" * 55)
    try:
        gflops = compute_gflops(model, input_shape, dev)
        print(f"  GFLOPs: {gflops:.2f} G")
    except Exception as e:
        gflops = None
        logger.error(f"GFLOPs computation failed: {e}")

    # ═══════════════════════════════════════════════════════════════════
    # 3. FPS
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 55)
    print("  3. FPS (吞吐量, 真实数据集)")
    print("=" * 55)
    fps, latency, measured_bs = measure_fps(
        model, test_loader,
        warmup=args.num_warmup,
        iters=args.num_iter,
        amp=args.amp,
    )
    print(f"  FPS     : {fps:.2f} images/s")
    print(f"  Latency : {latency:.3f} ms/batch (batch_size={measured_bs})")

    # ═══════════════════════════════════════════════════════════════════
    # Summary
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 55)
    print("  Summary")
    print("=" * 55)
    print(f"  Params : {fmt_params(total_p)}")
    if gflops is not None:
        print(f"  GFLOPs : {gflops:.2f} G")
    print(f"  FPS    : {fps:.2f}")
    print(f"  AMP    : {'ON' if args.amp else 'OFF'}")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
