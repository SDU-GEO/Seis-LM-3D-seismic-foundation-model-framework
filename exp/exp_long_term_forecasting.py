from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric, metric1
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
from transformers import AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig



warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        num_params = sum(param.numel() for param in model.parameters())
        print("parameters_scale: ", num_params)

        # 冻结
        # for name, param in model.named_parameters():
        #     param.requires_grad = False
        #     # print(f"Froze: {name}")
        # for name, param in model.cnn.named_parameters():
        #     param.requires_grad = True
        #     # print(f"Active: {name}")


        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.L1Loss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                if self.args.model == 'SeisExp':
                    outputs = self.model(batch_x)
                if self.args.model == 'SeisExp_Linear':
                    outputs = self.model(batch_x)
                if self.args.model == 'SeisExp_CNN':
                    outputs = self.model(batch_x)
                elif self.args.model == 'InversionNet':
                    outputs = self.model(batch_x)
                elif self.args.model == 'Transformer':
                    outputs = self.model(batch_x)
                elif self.args.model == 'MoETransformer':
                    outputs = self.model(batch_x)
                elif self.args.model == 'TimeLLM':
                    outputs = self.model(batch_x)

                loss = criterion(outputs, batch_y)
                total_loss.append(loss.item())

        total_loss = np.average(total_loss)
        self.model.train()

        return total_loss


    def train(self, setting):
        # self.model.load_state_dict(torch.load(os.path.join('/home/wangzy/Project/0.SeisExp-LM/checkpoints/SeisExp_CNN/checkpoint.pth')))
        # print("model load finish")

        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        # test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                if self.args.model == 'SeisExp':
                    outputs = self.model(batch_x)
                if self.args.model == 'SeisExp_Linear':
                    outputs = self.model(batch_x)
                if self.args.model == 'SeisExp_CNN':
                    outputs = self.model(batch_x)
                elif self.args.model == 'InversionNet':
                    outputs = self.model(batch_x)
                elif self.args.model == 'Transformer':
                    outputs = self.model(batch_x)
                elif self.args.model == 'MoETransformer':
                    outputs = self.model(batch_x)
                elif self.args.model == 'TimeLLM':
                    outputs = self.model(batch_x)

                loss = criterion(outputs, batch_y)
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            # test_loss = self.vali(test_data, test_loader, criterion)
            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, vali_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            print('Updating learning rate to', self.args.learning_rate)
            print('*******************************************************')

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model


    def test(self, setting, test=0):
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/7.LLM/Llama/checkpoint_scale.pth')))
            print('loading finish')

        test_data, test_loader = self._get_data(flag='test')

        preds = []
        trues = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                if self.args.model == 'SeisExp':
                    outputs = self.model(batch_x)
                if self.args.model == 'SeisExp_Linear':
                    outputs = self.model(batch_x)
                if self.args.model == 'SeisExp_CNN':
                    outputs = self.model(batch_x)
                elif self.args.model == 'InversionNet':
                    outputs = self.model(batch_x)
                elif self.args.model == 'Transformer':
                    outputs = self.model(batch_x)
                elif self.args.model == 'MoETransformer':
                    outputs = self.model(batch_x)
                elif self.args.model == 'TimeLLM':
                    outputs = self.model(batch_x)

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                preds.append(outputs)
                trues.append(batch_y)
        preds = np.array(preds)
        trues = np.array(trues)

        ############################ mse, mae, ssim ############################
        pred = preds.reshape(-1, preds.shape[2], preds.shape[3])
        true = trues.reshape(-1, trues.shape[2], trues.shape[3])
        print(pred.shape, true.shape)
        np.save('./checkpoints/pred.npy', pred)
        np.save('./checkpoints/true.npy', true)

        ############################ mse, mae, ssim ############################
        # print('test shape:', preds.shape, trues.shape)
        mae, mse, ssim = metric(preds, trues)
        print('mse:{}, mae:{}, ssim:{}'.format(mse, mae, ssim))











        # self.model.eval()
        # with torch.no_grad():
        #     # count = 0
        #     # loss_list = []
        #     # for i, (batch_x, batch_y) in enumerate(test_loader):
        #         # count += 1
        #         batch_x = np.load(self.args.testdata)

        #         rec = batch_x[0]
        #         scale = np.max(rec)
        #         extent = [0, 0.7, 1e-3 * 1000, 0]
        #         plot = plt.imshow(rec, vmin=-scale, vmax=scale, cmap='viridis', extent=extent)
        #         plt.title('Seismic detection data')
        #         plt.xlabel('Length of the detection area (km)')
        #         plt.ylabel('Detection time (s)')
        #         plt.savefig(self.args.datafigsave)
        #         plt.clf()
        #         # plt.close()

        #         batch_x = batch_x.reshape(1, batch_x.shape[0], batch_x.shape[1], batch_x.shape[2])
        #         batch_x = torch.from_numpy(batch_x)

        #         batch_x = batch_x.float().to(self.device)
        #         # batch_y = batch_y.float().to(self.device)

        #         if self.args.model == 'CNN':
        #             outputs = self.model(batch_x)
        #         elif self.args.model == 'PatchTST':
        #             outputs = self.model(batch_x)
        #         elif self.args.model == 'GSLM':
        #             outputs = self.model(batch_x)
        #         elif self.args.model == 'UPFWI':
        #             outputs = self.model(batch_x)
        #         else:
        #             outputs = self.model(batch_x)

        #         output = outputs.detach().cpu().numpy()
        #         output = output.reshape(output.shape[1], output.shape[2])
        #         # print(type(output))

        #         extent = [0, 0.7, 0, 0.7]
        #         plt.imshow(output, cmap='viridis', interpolation='nearest', extent=extent)  # cmap指定颜色映射
        #         # plt.colorbar()  # 添加颜色条
        #         plt.title('Seismic wave velocity distribution map')
        #         plt.xlabel('Length of the detection area (km)')
        #         plt.ylabel('Depth of the detection area (km)')
        #         # plt.show()

        #         plt.savefig(self.args.outputfigsave)




