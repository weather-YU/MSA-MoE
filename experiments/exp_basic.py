import os
import torch
import model.MambaClimateNet as MambaClimateNet
import model.MambaMoE as MambaMoE
import model.MoEBiMambaClimateNet as MoEBiMambaClimateNet
import model.MGTUMamba_JMoE as MGTUMamba_JMoE


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'MambaClimateNet': MambaClimateNet,
            'MambaMoE': MambaMoE,
            'MoEBiMambaClimateNet': MoEBiMambaClimateNet,
            'MGTUMamba_JMoE': MGTUMamba_JMoE,
        }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
