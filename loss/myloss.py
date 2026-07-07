from doctest import FAIL_FAST
from importlib.resources import path

from numpy import tensordot
import torch
import torch.nn as nn


class Pedal(nn.Module):

    def __init__(self, scale=10, k=10):
        super(Pedal, self).__init__()
        self.scale =scale
        self.k = k


    def forward(self, feature, centers, position, PatchMemory = None, vid=None, camid=None):

        loss = 0
       
        
        all_posvid = []
        for p in range(feature.size(0)):
            part_feat = feature[p, :, :]
            part_centers = centers[p, :, :]
            m, n = part_feat.size(0), part_centers.size(0)
            dist_map = part_feat.pow(2).sum(dim=1, keepdim=True).expand(m, n) + \
                       part_centers.pow(2).sum(dim=1, keepdim=True).expand(n, m).t()
            dist_map = dist_map.addmm(part_feat, part_centers.t(), beta=1, alpha=-2)
            
            trick = torch.arange(dist_map.size(1)).cuda().expand_as(dist_map)
            
            neg, index = dist_map[trick!=position.unsqueeze(dim=1).expand_as(dist_map)].view(dist_map.size(0), -1).sort(dim=1)
            
            pos_camid = torch.tensor(PatchMemory.camid).cuda()
            pos_camid = pos_camid[(index[:,:self.k])]
            flag = pos_camid != camid.unsqueeze(dim=1).expand_as(pos_camid)
            
            pos_vid = torch.tensor(PatchMemory.vid).cuda()
            pos_vid = pos_vid[(index[:,:self.k])]
            all_posvid.append(pos_vid)
            
            # logsumexp is numerically stable. The previous formulation
            # log(sum(exp(-scale*neg))) overflows for neg > ~9 (since exp(-90)≈1e-39 underflows
            # to 0, log(0) = -inf, and (-x + y) = inf - inf = NaN). Forward NaN is silenced by
            # `torch.where` below, but BACKWARD still propagates NaN through the graph,
            # which then poisons every parameter via clip_grad_norm_.
            x = torch.logsumexp(-self.scale * neg[:, :self.k], dim=1)
            y = torch.logsumexp(-self.scale * neg, dim=1)

            l = (-x + y).sum().div(feature.size(1))
            l = torch.where(torch.isnan(l), torch.full_like(l, 0.), l)
            loss += l
        loss = loss.div(feature.size(0))

        return loss, all_posvid



class Ipfl(nn.Module):
    def __init__(self, margin=1.0, p=2, eps=1e-6, max_iter=15, nearest=3, num=2, swap=False):

        super(Ipfl, self).__init__()
        self.margin = margin
        self.p = p
        self.eps = eps
        self.swap = swap
        self.max_iter = max_iter
        self.num = num
        self.nearest = nearest


    def forward(self, feature, centers):

        image_label = torch.arange(feature.size(0) // self.num).repeat(self.num, 1).transpose(0, 1).contiguous().view(-1)
        center_label = torch.arange(feature.size(0) // self.num)
        loss = 0
        size = 0

        for i in range(0, feature.size(0), 1):
            label = image_label[i]
            diff = (feature[i, :].expand_as(centers) - centers).pow(self.p).sum(dim=1)
            diff = torch.sqrt(diff)

            same = diff[center_label == label]
            sorted, index = diff[center_label != label].sort()
            trust_diff_label = []
            trust_diff = []

            # cycle ranking
            max_iter = self.max_iter if self.max_iter < index.size(0) else index.size(0)
            for j in range(max_iter):
                s = centers[center_label != label, :][index[j]]
                l = center_label[center_label != label][index[j]]

                sout = (s.expand_as(centers) - centers).pow(self.p).sum(dim=1)
                sout = sout.pow(1. / self.p)

                ssorted, sindex = torch.sort(sout)
                near = center_label[sindex[:self.nearest]]
                if (label not in near):  # view as different identity
                    trust_diff.append(sorted[j])
                    trust_diff_label.append(l)
                    break

            if len(trust_diff) == 0:
                trust_diff.append(torch.tensor([0.]).cuda())

            min_diff = torch.stack(trust_diff, dim=0).min()

            dist_hinge = torch.clamp(self.margin + same.mean() - min_diff, min=0.0)

            size += 1
            loss += dist_hinge

        loss = loss / size
        return loss


class TripletHard(nn.Module):
    def __init__(self, margin=1.0, p=2, eps=1e-5, swap=False, norm=False):
        super(TripletHard, self).__init__()
        self.margin = margin
        self.p = p
        self.eps = eps
        self.swap = swap
        self.norm = norm
        self.sigma = 3


    def forward(self, feature, label):

        if self.norm:
            feature = feature.div(feature.norm(dim=1).unsqueeze(1))
        loss = 0

        m, n = feature.size(0), feature.size(0)
        dist_map = feature.pow(2).sum(dim=1, keepdim=True).expand(m, n) + \
                   feature.pow(2).sum(dim=1, keepdim=True).expand(n, m).t() + self.eps
        dist_map.addmm_(1, -2, feature, feature.t()).sqrt_()

        sorted, index = dist_map.sort(dim=1)

        for i in range(feature.size(0)):

            same = sorted[i, :][label[index[i, :]] == label[i]]
            diff = sorted[i, :][label[index[i, :]] != label[i]]
            dist_hinge = torch.clamp(self.margin + same[1] - diff.min(), min=0.0)
            loss += dist_hinge

        loss = loss / (feature.size(0))
        return loss
