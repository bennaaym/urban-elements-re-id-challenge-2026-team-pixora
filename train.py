import torch
torch.multiprocessing.set_sharing_strategy('file_system')

from processor.part_attention_vit_processor import part_attention_vit_do_train_with_amp
from utils.logger import setup_logger
from data.build_DG_dataloader import build_reid_train_loader, build_reid_test_loader
from model import make_model
from model.grl import CameraClassifier, build_cam_lut
from solver import make_optimizer
from solver.scheduler_factory import create_scheduler
from loss.build_loss import build_loss
import random
import torch
import numpy as np
import os
import argparse
from config import cfg
import loss as Patchloss

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="ReID Training")
    parser.add_argument(
        "--config_file",
        default="config/UrbanElementsReID_train.yml",
        help="path to config file (default: Urban Elements V3.2 training recipe)",
        type=str,
    )

    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)
    parser.add_argument("--local_rank", default=0, type=int)
    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    set_seed(cfg.SOLVER.SEED)

    if cfg.MODEL.DIST_TRAIN:
        torch.cuda.set_device(args.local_rank)

    output_dir = os.path.join(cfg.LOG_ROOT, cfg.LOG_NAME)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("PAT", output_dir, if_train=True)
    logger.info("Saving model in the path :{}".format(output_dir))
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    if cfg.MODEL.DIST_TRAIN:
        torch.distributed.init_process_group(backend='nccl', init_method='env://')

    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID

    # build DG train loader
    train_loader = build_reid_train_loader(cfg)
    # build DG validate loader
    val_name = cfg.DATASETS.TEST[0]
    val_loader, num_query = build_reid_test_loader(cfg, val_name)
    num_classes = len(train_loader.dataset.pids)
    model_name = cfg.MODEL.NAME
    model = make_model(cfg, modelname=model_name, num_class=num_classes, camera_num=None, view_num=None)

    # P0.2.b: warm-start from a previous checkpoint if cfg.TEST.WEIGHT is set.
    # Without this, training always restarts from ImageNet-pretrained weights even
    # when a TEST.WEIGHT is supplied — the supposed "warm-start" was previously
    # documented but never actually wired up. Empty string means "from scratch",
    # which preserves the default behaviour.
    if getattr(cfg.TEST, "WEIGHT", "") and os.path.isfile(cfg.TEST.WEIGHT):
        logger.info("====== warm-start from checkpoint: %s ======", cfg.TEST.WEIGHT)
        model.load_param(cfg.TEST.WEIGHT)

    if cfg.MODEL.FREEZE_PATCH_EMBED and 'resnet' not in cfg.MODEL.NAME: # trick from moco v3
        model.base.patch_embed.proj.weight.requires_grad = False
        model.base.patch_embed.proj.bias.requires_grad = False
        print("====== freeze patch_embed for stability ======")

    # torch.compile disabled: saves state_dict with _orig_mod. prefix which breaks load_param
    print("====== torch.compile disabled (eager mode) ======")

    loss_func, center_cri = build_loss(cfg, num_classes=num_classes)

    optimizer = make_optimizer(cfg, model)
    scheduler = create_scheduler(cfg, optimizer)

    # GRL: build camera classifier and attach its params to the main optimizer
    cam_classifier = None
    cam_lut = None
    if cfg.MODEL.GRL.ENABLED:
        logger.info("====== GRL enabled: scanning train loader for camera IDs ======")
        num_cameras, cam_lut = build_cam_lut(train_loader)
        logger.info("====== GRL: found {} cameras ======".format(num_cameras))
        cam_classifier = CameraClassifier(
            in_dim=model.in_planes,
            num_cameras=num_cameras,
            lambda_=0.0,
        ).cuda()
        # Add cam head params as an extra optimizer group so GradScaler covers them.
        # Use a 5× higher base LR — the cam head is freshly initialised.
        optimizer.add_param_group({
            'params': list(cam_classifier.parameters()),
            'lr': cfg.SOLVER.BASE_LR * 5.0,
            'weight_decay': 1e-4,
        })
        logger.info("====== GRL CameraClassifier: in_dim={} num_cameras={} ======".format(
            model.in_planes, num_cameras))

    ################## patch loss ####################
    patch_centers = Patchloss.PatchMemory(momentum=0.1, num=1)
    pc_criterion = Patchloss.Pedal(scale=cfg.MODEL.PC_SCALE, k=cfg.MODEL.CLUSTER_K).cuda()
    if cfg.MODEL.SOFT_LABEL and cfg.MODEL.NAME == 'part_attention_vit':
        print("========using soft label========")
    ################## patch loss ####################
    
    if model_name != "part_attention_vit":
        raise ValueError(
            "This repo supports Urban Elements training only; MODEL.NAME must be "
            "'part_attention_vit' (got {!r}).".format(model_name)
        )
    part_attention_vit_do_train_with_amp(
        cfg,
        model,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
        loss_func,
        num_query,
        args.local_rank,
        patch_centers=patch_centers,
        pc_criterion=pc_criterion,
        cam_classifier=cam_classifier,
        cam_lut=cam_lut,
    )
