import argparse
import os
import datetime
import random

import torch
import torch.optim as Optim
import numpy as np
import tqdm
import numpy as np
from scipy.spatial import cKDTree

from tensorboardX import SummaryWriter


import sys
sys.path.append('models')
from models import DPCR
from metrics.metric import l1_cd
from metrics.loss import cd_loss_L1, emd_loss
from visualization import plot_pcd_one_view

#创建实参dir_path文件夹名
def make_dir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

#将message信息写入到文件对象fd(日志记录logger.log)并打印
def log(fd,  message, time=True):
    if time:
        message = ' ==> '.join([datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), message])
    fd.write(message + '\n')
    fd.flush()
    print(message)

#输入：params命令行解析对象
#返回：训练模型保存ckpt，训练图片文件夹，文件对象fd，记录训练/验证损失
#功能：创建文件夹、日志以及输出台打印相关信息
def prepare_logger(params):
    # prepare logger directory
    make_dir(params.log_dir)#日志文件名
    make_dir(os.path.join(params.log_dir, params.exp_name))#实验名

    logger_path = os.path.join(params.log_dir, params.exp_name, params.category)
    ckpt_dir = os.path.join(params.log_dir, params.exp_name, params.category, 'checkpoints')
    epochs_dir = os.path.join(params.log_dir, params.exp_name, params.category, 'epochs')

    make_dir(logger_path)
    make_dir(ckpt_dir)
    make_dir(epochs_dir)#创建训练图片保存文件夹

    logger_file = os.path.join(params.log_dir, params.exp_name, params.category, 'logger.log')
    log_fd = open(logger_file, 'a')

    log(log_fd, "Experiment: {}".format(params.exp_name), False)
    log(log_fd, "Logger directory: {}".format(logger_path), False)
    log(log_fd, str(params), False)

    train_writer = SummaryWriter(os.path.join(logger_path, 'train'))
    val_writer = SummaryWriter(os.path.join(logger_path, 'val'))

    return ckpt_dir, epochs_dir, log_fd, train_writer, val_writer


def random_sample_pc(batch_c_pc, npoint):
    # 下采样作为partial_pc：proc_pc
    B = len(batch_c_pc)
    proc_pc = torch.zeros((B, npoint, 3)).float().to(params.device)
    for pc_idx in range(B):
        one_pc = batch_c_pc[pc_idx]  # [Ni, 3]

        N = len(one_pc)  # Ni
        if N > npoint:
            # random sample some of them
            idx = np.random.choice(N, npoint, replace=False)
            idx = torch.from_numpy(idx).long().to(params.device)
            one_pc = one_pc[idx]
        elif N < npoint:
            # just duplicate to the number
            duplicated_pc = one_pc
            num = npoint // N - 1
            for i in range(num):
                duplicated_pc = torch.cat([
                    duplicated_pc, one_pc
                ], dim=0)
            num = npoint - len(duplicated_pc)
            # random sample the remaining
            idx = np.random.choice(N, num, replace=False)
            idx = torch.from_numpy(idx).long().to(params.device)
            one_pc = torch.cat([
                duplicated_pc, one_pc[idx]
            ], dim=0)
        proc_pc[pc_idx] = one_pc
    return proc_pc

def train(params):
    torch.backends.cudnn.benchmark = True

    ckpt_dir, epochs_dir, log_fd, train_writer, val_writer = prepare_logger(params)

    log(log_fd, 'Loading Data...')


    #新的数据读入
    
    train_npz = np.load(params.data_root)
    if params.sample_num == 512:
        train_p_pc = train_npz['train_pc_512'][..., :3]
        train_c_pc = train_npz['train_pc_1024'][..., :3]

        val_p_pc = train_npz['test_pc_512'][..., :3]
        val_c_pc = train_npz['test_pc_1024'][..., :3]
    if params.sample_num == 1024:
        train_p_pc = train_npz['train_pc_1024'][..., :3]
        train_c_pc = train_npz['train_pc_2048'][..., :3]

        val_p_pc = train_npz['val_pc_1024'][..., :3]
        val_c_pc = train_npz['val_pc_2048'][..., :3]

    log(log_fd, "Dataset loaded!")

    #numcoarse设置恢复点云的点数
    numcoarse = params.numcoarse
    model = DPCR(numcoarse).to(params.device)


    # optimizer
    optimizer = Optim.Adam(model.parameters(), lr=params.lr, betas=(0.9, 0.999))
    lr_schedual = Optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.7)

    #记录len(train_c_pc) / params.batch_size) = batch, batch//frequency为每次记录之间的批次间隔有多少批
    step = (len(train_c_pc) / params.batch_size) // params.log_frequency


    # training
    best_cd_l1 = 1e8
    best_epoch_l1 = -1
    train_step, val_step = 0, 0
    for epoch in tqdm.trange(0, params.epochs + 1):
        # hyperparameter alpha
        if train_step < 10000:
            alpha = 0.01
        elif train_step < 20000:
            alpha = 0.1
        elif train_step < 50000:
            alpha = 0.5
        else:
            alpha = 1.0

        # training
        model.train()
        # total_cd_l1 = 0.0

        #count 用于记录执行的第几批次
        count = 0
        for i in range(0,len(train_c_pc),params.batch_size):
            
            count += 1
            batch_c_pc = train_c_pc[i:i + params.batch_size]  #[B, k, 3]
            batch_c_pc = torch.from_numpy(batch_c_pc)
            batch_p_pc = train_p_pc[i:i + params.batch_size]  # [B, k, 3]
            batch_p_pc = torch.from_numpy(batch_p_pc)

            p, c = batch_p_pc.to(params.device), batch_c_pc.to(params.device)

            optimizer.zero_grad()

            coarse_pred = model(p)

            # loss function
            if params.coarse_loss == 'cd':
                loss1 = cd_loss_L1(coarse_pred, c)
            elif params.coarse_loss == 'emd':
                coarse_c = c[:, :1024, :]
                loss1 = emd_loss(coarse_pred, coarse_c)
            else:
                raise ValueError('Not implemented loss {}'.format(params.coarse_loss))


            loss1.backward()
            optimizer.step()
            
            if (count) % step == 0:
                # log(log_fd, "Training Epoch [{:03d}/{:03d}] - Iteration [{:03d}/{:03d}]: coarse loss = {:.6f}, dense l1 cd = {:.6f}, total loss = {:.6f}"
                #     .format(epoch, params.epochs, i + 1, len(train_pc), loss1.item() * 1e3, loss2.item() * 1e3, loss.item() * 1e3))
                log(log_fd, "Training Epoch [{:03d}/{:03d}] - Iteration [{:03d}/{:03d}]: coarse loss = {:.6f}"
                     .format(epoch, params.epochs, i + 1, len(train_c_pc), loss1.item() * 1e3))
                count = 0

            train_writer.add_scalar('coarse', loss1.item(), train_step)
            # train_writer.add_scalar('dense', loss2.item(), train_step)
            # train_writer.add_scalar('total', loss.item(), train_step)
            train_step += 1
        lr_schedual.step()

        # evaluation
        model.eval()
        total_cd_l1 = 0.0
        with torch.no_grad():
            val_batch = len(val_c_pc)// params.batch_size
            rand_iter = random.randint(0, val_batch- 1)  #挑选随机一个批次中展示
            # for i, (p, c) in enumerate(val_dataloader):
            index_iter = 0  #迭代批次计数
            for i in range(0, len(val_c_pc), params.batch_size):  #样本数为2560，每个点云数据为2048个点

                batch_v_pc = val_c_pc[i:i + params.batch_size]  # [B, 2048, 3]
                batch_v_pc = batch_v_pc.astype(np.float32)
                batch_v_pc = torch.from_numpy(batch_v_pc)[..., :3]
                # batch_v_pc = random_sample_pc(batch_v_pc, params.numcoarse)
                batch_v_p_pc = val_p_pc[i:i + params.batch_size]  # [B, 2048, 3]
                batch_v_p_pc = batch_v_p_pc.astype(np.float32)
                batch_v_p_pc = torch.from_numpy(batch_v_p_pc)[..., :3]
                # batch_v_p_pc = random_sample_pc(batch_v_p_pc, params.sample_num)

                # batch_v_p_pc = random_sample_pc(batch_v_pc,1024) #[B,1024,3]
                p, c = batch_v_p_pc.to(params.device), batch_v_pc.to(params.device)
                coarse_pred = model(p)
                total_cd_l1 += l1_cd(coarse_pred, c).item()

                # save into image
                if rand_iter == index_iter:
                    index = random.randint(0, coarse_pred.shape[0] - 1)
                    plot_pcd_one_view(os.path.join(epochs_dir, 'epoch_{:03d}_batch{:03d}.png'.format(epoch,index)),
                                      [p[index].detach().cpu().numpy(), coarse_pred[index].detach().cpu().numpy(), coarse_pred[index].detach().cpu().numpy(), c[index].detach().cpu().numpy()],
                                      ['Input', 'Coarse', 'coarse', 'Ground Truth'], xlim=(-0.35, 0.35), ylim=(-0.35, 0.35), zlim=(-0.35, 0.35))
                index_iter += 1
            total_cd_l1 /= len(val_c_pc)
            val_writer.add_scalar('l1_cd', total_cd_l1, val_step)
            val_step += 1

            log(log_fd, "Validate Epoch [{:03d}/{:03d}]: L1 Chamfer Distance = {:.6f}".format(epoch, params.epochs, total_cd_l1 * 1e3))
        
        if total_cd_l1 < best_cd_l1:
            best_epoch_l1 = epoch
            best_cd_l1 = total_cd_l1
            torch.save(model.state_dict(), os.path.join(ckpt_dir, 'best_l1_cd.pth'))


            
    log(log_fd, 'Best l1 cd model in epoch {}, the minimum l1 cd is {}'.format(best_epoch_l1, best_cd_l1 * 1e3))
    log_fd.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser('ADDR')
    parser.add_argument('--exp_name', type=str, default='SN_P512_C1024_att', help='Tag of experiment')
    parser.add_argument('--data_root', type=str, default='', help='')
    parser.add_argument('--sample_num', type=int, default=1024, help='num of sample pc')
    parser.add_argument('--numcoarse', type=int, default=2048, help='num of sample')
    parser.add_argument('--log_dir', type=str, default='log', help='Logger directory')
    parser.add_argument('--ckpt_path', type=str, default=None, help='The path of pretrained model')
    parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate')
    parser.add_argument('--category', type=str, default='all', help='Category of point clouds')
    parser.add_argument('--epochs', type=int, default=300, help='Epochs of training')
    parser.add_argument('--batch_size', type=int, default=30, help='Batch size for data loader')
    parser.add_argument('--coarse_loss', type=str, default='cd', help='loss function for coarse point cloud')
    parser.add_argument('--device', type=str, default='cuda:0', help='device for training')
    parser.add_argument('--log_frequency', type=int, default=10, help='Logger frequency in every epoch')
    parser.add_argument('--save_frequency', type=int, default=10, help='Model saving frequency')
    params = parser.parse_args()
    
    train(params)
