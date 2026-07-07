import logging
import os
import random
import time
import torch
import torch.nn as nn
from model.make_model import make_model
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval
from torch.cuda import amp
import torch.distributed as dist
import torch.nn.functional as F
from data.build_DG_dataloader import build_reid_test_loader, build_reid_train_loader
from torch.utils.tensorboard import SummaryWriter

def part_attention_vit_do_train_with_amp(cfg,
             model,
             train_loader,
             val_loader,
             optimizer,
             scheduler,
             loss_fn,
             num_query, local_rank,
             patch_centers = None,
             pc_criterion= None,
             cam_classifier=None,
             cam_lut=None):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD

    device = "cuda"
    epochs = cfg.SOLVER.MAX_EPOCHS

    logger = logging.getLogger("PAT.train")
    logger.info('start training')
    tb_path = os.path.join(cfg.TB_LOG_ROOT, cfg.LOG_NAME)
    tbWriter = SummaryWriter(tb_path)
    print("saving tblog to {}".format(tb_path))
    
    if device:
        model.to(local_rank)
        if torch.cuda.device_count() > 1 and cfg.MODEL.DIST_TRAIN:
            print('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)

    total_loss_meter = AverageMeter()
    reid_loss_meter = AverageMeter()
    pc_loss_meter = AverageMeter()
    cam_loss_meter = AverageMeter()
    cam_acc_meter = AverageMeter()
    acc_meter = AverageMeter()

    grl_enabled = (cam_classifier is not None) and getattr(cfg.MODEL, 'GRL', None) is not None and cfg.MODEL.GRL.ENABLED

    # P0.2.c: max_rank=100 to match the Kaggle metric (mAP@100).
    evaluator = R1_mAP_eval(num_query, max_rank=100, feat_norm=cfg.TEST.FEAT_NORM)
    # AMP re-enabled after fixing the real root cause (logsumexp in Pedal + NaN-grad guard).
    # Diagnosis confirmed NaN was never an fp16 issue — it was backward NaN from log(sum(exp(...))).
    USE_AMP = True
    scaler = amp.GradScaler(init_scale=512, enabled=USE_AMP)
    batch_size = cfg.SOLVER.IMS_PER_BATCH
    nan_report_count = [0]  # cap diagnostic prints to first 5 occurrences
    NAN_REPORT_LIMIT = 5
    # train
    if cfg.MODEL.PC_LOSS:
        _n_init_batches = len(train_loader)
        print(f'initialize the centers  (0/{_n_init_batches})', flush=True)
        model.train()
        for i, informations in enumerate(train_loader):
            with torch.no_grad():
                input = informations['images'].cuda(non_blocking=True)
                vid = informations['targets']
                camid = informations['camid']
                path = informations['img_path']

                _, _, layerwise_feat_list = model(input)
                patch_centers.get_soft_label(path, layerwise_feat_list[-1], vid=vid, camid=camid)
            if (i + 1) % 50 == 0 or (i + 1) == _n_init_batches:
                print(f'initialize the centers  ({i + 1}/{_n_init_batches})', flush=True)
        print('initialization done')
    
    best_mAP = 0.0
    best_index = 1
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        total_loss_meter.reset()
        reid_loss_meter.reset()
        acc_meter.reset()
        pc_loss_meter.reset()
        cam_loss_meter.reset()
        cam_acc_meter.reset()
        evaluator.reset()
        scheduler.step(epoch)
        model.train()

        # GRL lambda schedule: zero for warmup epochs, then linear ramp to LAMBDA_MAX
        if grl_enabled:
            warmup_ep = cfg.MODEL.GRL.WARMUP_EPOCHS
            lambda_max = cfg.MODEL.GRL.LAMBDA_MAX
            if epoch <= warmup_ep:
                lambda_grl = 0.0
            else:
                progress = (epoch - warmup_ep) / max(1, epochs - warmup_ep)
                lambda_grl = lambda_max * min(progress, 1.0)
            cam_classifier.set_lambda(lambda_grl)
        else:
            lambda_grl = 0.0

        for n_iter, informations in enumerate(train_loader):
            img = informations['images']
            vid = informations['targets']
            camid = informations['camid']
            img_path = informations['img_path']
            others = informations['others']
            t_domains = others['domains'] if isinstance(others, dict) else torch.zeros(img.size(0), dtype=torch.long)

            optimizer.zero_grad()
            img = img.to(device)
            target = vid.to(device)
            target_cam = camid.to(device)
            t_domains = t_domains.to(device)

            model.to(device)
            with amp.autocast(enabled=USE_AMP):
                score, layerwise_global_feat, layerwise_feat_list = model(img)

                ############## patch learning ######################
                safe_layerwise = [torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
                                  for t in layerwise_feat_list[-1]]
                patch_agent, position = patch_centers.get_soft_label(img_path, safe_layerwise, vid=vid, camid=camid)
                l_ploss = cfg.MODEL.PC_LR
                if cfg.MODEL.PC_LOSS:
                    feat = torch.stack(safe_layerwise, dim=0)
                    feat = feat[:,::1,:]
                    ploss, all_posvid = pc_criterion(feat, patch_agent, position, patch_centers, vid=target, camid=target_cam)
                else:
                    ploss = torch.tensor([0.]).cuda()
                    all_posvid = None

            # ---- per-iter NaN diagnostic (capped to first NAN_REPORT_LIMIT) ----
            cls_raw = layerwise_global_feat[-1]
            cls_nan_mask = ~torch.isfinite(cls_raw)
            cls_bad_per_sample = cls_nan_mask.any(dim=1)
            score_nan_mask = ~torch.isfinite(score)
            score_bad_per_sample = score_nan_mask.any(dim=1)
            n_cls_bad = cls_bad_per_sample.sum().item()
            n_score_bad = score_bad_per_sample.sum().item()

            if (n_cls_bad > 0 or n_score_bad > 0) and nan_report_count[0] < NAN_REPORT_LIMIT:
                with torch.no_grad():
                    finite_cls = cls_raw[~cls_bad_per_sample]
                    cls_finite_max = finite_cls.abs().max().item() if finite_cls.numel() > 0 else float('nan')
                    finite_score = score[~score_bad_per_sample]
                    score_finite_max = finite_score.abs().max().item() if finite_score.numel() > 0 else float('nan')
                logger.warning(
                    "[NaN/Inf] ep{} it{}: cls_bad={}/{} score_bad={}/{} "
                    "cls_finite_absmax={:.2e} score_finite_absmax={:.2e}".format(
                        epoch, n_iter, n_cls_bad, cls_raw.size(0),
                        n_score_bad, score.size(0), cls_finite_max, score_finite_max))
                nan_report_count[0] += 1

            # Use raw features for reid loss (no nan_to_num) so that NaN/Inf
            # propagates naturally into the loss → NaN/Inf loss check below
            # skips the iter, matching the behaviour of the original best model.
            cls_feat = layerwise_global_feat[-1].float()
            score_f  = score.float()

            if cfg.MODEL.PC_LOSS:
                reid_loss = loss_fn(score_f, cls_feat, target,
                                    all_posvid=all_posvid, soft_label=cfg.MODEL.SOFT_LABEL,
                                    soft_weight=cfg.MODEL.SOFT_WEIGHT, soft_lambda=cfg.MODEL.SOFT_LAMBDA)
            else:
                reid_loss = loss_fn(score_f, cls_feat, target,
                                    soft_label=cfg.MODEL.SOFT_LABEL)

            # Camera-adversarial loss (GRL)
            if grl_enabled:
                with torch.cuda.amp.autocast(enabled=False):
                    mapped_cam = cam_lut[target_cam]
                    cam_logits = cam_classifier(cls_feat)
                    cam_loss = F.cross_entropy(cam_logits, mapped_cam)
            else:
                cam_loss = torch.tensor(0.0, device=device)

            if not torch.isfinite(reid_loss) or not torch.isfinite(ploss):
                if nan_report_count[0] < NAN_REPORT_LIMIT:
                    logger.warning("Non-finite LOSS @ epoch {} iter {}: reid={} pc={}".format(
                        epoch, n_iter, reid_loss.item(), ploss.item()))
                    nan_report_count[0] += 1
                optimizer.zero_grad()
                if USE_AMP:
                    scaler.update()
                continue

            total_loss = reid_loss + l_ploss * ploss + cam_loss

            if USE_AMP:
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
            else:
                total_loss.backward()

            grad_finite = True
            for p in model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    grad_finite = False
                    break

            if not grad_finite:
                if nan_report_count[0] < NAN_REPORT_LIMIT:
                    logger.warning("[NaN/Inf grad] ep{} it{}: skipping optimizer step".format(epoch, n_iter))
                    nan_report_count[0] += 1
                optimizer.zero_grad()
                if USE_AMP:
                    scaler.update()
                continue

            if USE_AMP:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            # score = scores[-1]
            if isinstance(score, list):
                acc = (score[0].max(1)[1] == target).float().mean()
            else:
                acc = (score.max(1)[1] == target).float().mean()

            total_loss_meter.update(total_loss.item(), img.shape[0])
            reid_loss_meter.update(reid_loss.item(), img.shape[0])
            acc_meter.update(acc, 1)
            pc_loss_meter.update(ploss.item(), img.shape[0])
            if grl_enabled:
                cam_loss_meter.update(cam_loss.item(), img.shape[0])
                with torch.no_grad():
                    cam_pred = cam_logits.argmax(dim=1)
                    cam_acc_meter.update((cam_pred == mapped_cam).float().mean().item(), 1)

            torch.cuda.synchronize()
            if (n_iter + 1) % log_period == 0:
                if grl_enabled:
                    logger.info(
                        "Epoch[{}] Iter[{}/{}] total={:.3f} reid={:.3f} pc={:.3f} "
                        "cam={:.3f} λ={:.4f} id_acc={:.3f} cam_acc={:.3f} lr={:.2e}".format(
                            epoch, n_iter+1, len(train_loader),
                            total_loss_meter.avg, reid_loss_meter.avg, pc_loss_meter.avg,
                            cam_loss_meter.avg, lambda_grl,
                            acc_meter.avg, cam_acc_meter.avg, scheduler._get_lr(epoch)[0]))
                else:
                    logger.info("Epoch[{}] Iteration[{}/{}] total_loss: {:.3f}, reid_loss: {:.3f}, pc_loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}"
                    .format(epoch, n_iter+1, len(train_loader), total_loss_meter.avg,
                    reid_loss_meter.avg, pc_loss_meter.avg, acc_meter.avg, scheduler._get_lr(epoch)[0]))
                tbWriter.add_scalar('train/reid_loss', reid_loss_meter.avg, n_iter+1+(epoch-1)*len(train_loader))
                tbWriter.add_scalar('train/acc', acc_meter.avg, n_iter+1+(epoch-1)*len(train_loader))
                tbWriter.add_scalar("train/pc_loss", pc_loss_meter.avg, n_iter+1+(epoch-1)*len(train_loader))
                if grl_enabled:
                    tbWriter.add_scalar('train/cam_loss', cam_loss_meter.avg, n_iter+1+(epoch-1)*len(train_loader))
                    tbWriter.add_scalar('train/lambda_grl', lambda_grl, n_iter+1+(epoch-1)*len(train_loader))

        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)
        if cfg.MODEL.DIST_TRAIN:
            pass
        else:
            logger.info("Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]".format(epoch, time_per_batch, cfg.SOLVER.IMS_PER_BATCH / time_per_batch))

        log_path = os.path.join(cfg.LOG_ROOT, cfg.LOG_NAME)
        
        if epoch % checkpoint_period == 0:
            if False:  # inference skipped — evaluate manually with compare_checkpoints.sh
                best_mAP = mAP
                best_index = epoch
                logger.info("=====best epoch: {}=====".format(best_index))
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    torch.save(model.state_dict(),
                               os.path.join(log_path, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))
            else:
                torch.save(model.state_dict(),
                           os.path.join(log_path, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))

            # Phase 8: Specker-style early snapshot — epoch 40 survives end-of-training cleanup
            if epoch == 40:
                snapshot_path = os.path.join(log_path, cfg.MODEL.NAME + '_ep40_snapshot.pth')
                torch.save(model.state_dict(), snapshot_path)
                logger.info("Saved Specker-style epoch-40 snapshot to {}".format(snapshot_path))
        torch.cuda.empty_cache()

    logger.info("Training complete. All checkpoints saved to {}. Run compare_checkpoints.sh to evaluate.".format(log_path))

def do_inference(cfg,
                 model,
                 val_loader,
                 num_query):
    device = "cuda"
    logger = logging.getLogger("PAT.test")
    logger.info("Enter inferencing")

    # P0.2.c: max_rank=100 to match the Kaggle metric (mAP@100).
    evaluator = R1_mAP_eval(num_query, max_rank=100, feat_norm=cfg.TEST.FEAT_NORM)
    evaluator.reset()

    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for inference'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    model.eval()
    img_path_list = []
    t0 = time.time()
    for n_iter, informations in enumerate(val_loader):
        img = informations['images']
        pid = informations['targets']
        camids = informations['camid']
        imgpath = informations['img_path']
        with torch.no_grad():
            img = img.to(device)
            feat = model(img)
            evaluator.update((feat, pid, camids))
            img_path_list.extend(imgpath)

    cmc, mAP, _, _, _, _, _ = evaluator.compute()
    logger.info("Validation Results ")
    logger.info("mAP: {:.1%}".format(mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
    logger.info("total inference time: {:.2f}".format(time.time() - t0))
    return cmc, mAP