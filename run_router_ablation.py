import sys, os, argparse, torch, random, numpy as np
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from experiments.exp_long_term_forecasting import Exp_Long_Term_Forecast
from ablation_study.models.model_router import RouterJMambaMoEForecast

class Exp_Router(Exp_Long_Term_Forecast):
    def _build_model(self):
        model = RouterJMambaMoEForecast(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = torch.nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

def main():
    fix_seed = 2024
    random.seed(fix_seed); torch.manual_seed(fix_seed); np.random.seed(fix_seed)
    p = argparse.ArgumentParser(description='router comparison')
    p.add_argument('--router_type', type=str, required=True, choices=['hidden','vol','mmd'])
    p.add_argument('--data', type=str, default='custom')
    p.add_argument('--root_path', type=str, default='./dataset/')
    p.add_argument('--data_path', type=str, default='China.csv')
    p.add_argument('--features', type=str, default='M')
    p.add_argument('--target', type=str, default='OT')
    p.add_argument('--freq', type=str, default='h')
    p.add_argument('--embed', type=str, default='timeF')
    p.add_argument('--inverse', action='store_true', default=False)
    p.add_argument('--output_attention', action='store_true', default=False)
    p.add_argument('--seq_len', type=int, default=96)
    p.add_argument('--label_len', type=int, default=48)
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--enc_in', type=int, default=7)
    p.add_argument('--dec_in', type=int, default=7)
    p.add_argument('--c_out', type=int, default=7)
    p.add_argument('--d_model', type=int, default=256)
    p.add_argument('--d_state', type=int, default=8)
    p.add_argument('--d_ff', type=int, default=256)
    p.add_argument('--e_layers', type=int, default=2)
    p.add_argument('--num_experts', type=int, default=8)
    p.add_argument('--top_k', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--train_epochs', type=int, default=20)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--learning_rate', type=float, default=0.0001)
    p.add_argument('--loss', type=str, default='MSE')
    p.add_argument('--lradj', type=str, default='type1')
    p.add_argument('--lb_weight', type=float, default=0.01)
    p.add_argument('--use_amp', action='store_true', default=False)
    p.add_argument('--itr', type=int, default=1)
    p.add_argument('--des', type=str, default='test')
    p.add_argument('--use_gpu', type=bool, default=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--use_multi_gpu', action='store_true', default=False)
    p.add_argument('--devices', type=str, default='0')
    p.add_argument('--checkpoints', type=str, default='./ablation_study/checkpoints_router/')
    args = p.parse_args()
    args.use_gpu = torch.cuda.is_available() and args.use_gpu
    exp = Exp_Router(args)
    setting = "router_%s_%s_pl%d" % (args.router_type, args.data_path.replace('.csv',''), args.pred_len)
    exp.train(setting)
    exp.test(setting)
    torch.cuda.empty_cache()

if __name__ == '__main__':
    main()
