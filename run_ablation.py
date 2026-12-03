import sys
import os
import argparse
import torch
import random
import numpy as np

# 确保当前目录和项目根目录在路径中
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from experiments.exp_long_term_forecasting import Exp_Long_Term_Forecast
from model.MGTUMamba_JMoE import JMambaMoEForecast

# --- 核心：导入消融变体 ---
# 初始化为 None，防止导入失败导致程序崩溃
Model_wo_VPR = None
Model_wo_MGTU = None
Model_wo_Dual = None
Model_wo_Hetero = None
Model_wo_Router = None
Model_wo_Fusion = None

try:
    from ablation_study.models.model_wo_VPR import Model as Model_wo_VPR
    print("成功加载: wo_VPR")
except ImportError as e:
    print(f"警告: wo_VPR 导入失败: {e}")

try:
    from ablation_study.models.model_wo_MGTU import Model as Model_wo_MGTU
    print("成功加载: wo_MGTU")
except ImportError as e:
    print(f"警告: wo_MGTU 导入失败: {e}")

try:
    from ablation_study.models.model_wo_Dual import Model as Model_wo_Dual
    print("成功加载: wo_Dual")
except ImportError as e:
    print(f"警告: wo_Dual 导入失败: {e}")

try:
    from ablation_study.models.model_wo_Hetero import Model as Model_wo_Hetero
    print("成功加载: wo_Hetero")
except ImportError as e:
    print(f"警告: wo_Hetero 导入失败: {e}")

try:
    from ablation_study.models.model_wo_Router import Model as Model_wo_Router
    print("成功加载: wo_Router")
except ImportError as e:
    print(f"警告: wo_Router 导入失败: {e}")

try:
    from ablation_study.models.model_wo_Fusion import Model as Model_wo_Fusion
    print("成功加载: wo_Fusion")
except ImportError as e:
    print(f"警告: wo_Fusion 导入失败: {e}")


# --- 核心：通过继承重定向结果保存路径 ---
class Exp_Ablation(Exp_Long_Term_Forecast):
    def _build_model(self):
        # 建立模型名称与类的映射
        ablation_model_dict = {
            'JMambaMoE': JMambaMoEForecast,
            'wo_VPR': Model_wo_VPR,
            'wo_MGTU': Model_wo_MGTU,
            'wo_Dual': Model_wo_Dual,
            'wo_Hetero': Model_wo_Hetero,
            'wo_Router': Model_wo_Router,
            'wo_Fusion': Model_wo_Fusion,
        }
        
        if self.args.model in ablation_model_dict:
            model_class = ablation_model_dict[self.args.model]
            if model_class is None:
                raise ImportError(f"错误: 您尝试运行 '{self.args.model}'，但对应的模型文件未找到或导入失败。")
            
            model = model_class(self.args).float()
            
            if self.args.use_multi_gpu and self.args.use_gpu:
                model = torch.nn.DataParallel(model, device_ids=self.args.device_ids)
            return model
        else:
            # 如果不在字典里，尝试调用父类默认构建方法
            return super(Exp_Ablation, self)._build_model()

    def test(self, setting, test=0):
        # 强制将结果保存到 ablation_study/results
        self.args.results = './ablation_study/results/'
        if not os.path.exists(self.args.results):
            os.makedirs(self.args.results)
        print(f">>> 消融实验测试结果将保存至: {self.args.results}")
        super(Exp_Ablation, self).test(setting, test)

def main():
    fix_seed = 2024
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    parser = argparse.ArgumentParser(description='ClimMamba-MoE 消融实验运行脚本')

    # 1. 基本配置 - 关键修改：choices 增加了 'wo_VPR'
    parser.add_argument('--model', type=str, required=True, 
                        choices=['JMambaMoE', 'wo_VPR', 'wo_MGTU', 'wo_Dual', 'wo_Hetero', 'wo_Router', 'wo_Fusion'],
                        help='选择要运行的模型变体')
    parser.add_argument('--root_path', type=str, default='./dataset/', help='数据根目录')
    parser.add_argument('--data_path', type=str, default='China.csv', help='数据文件名')
    parser.add_argument('--checkpoints', type=str, default='./ablation_study/checkpoints/', help='模型检查点保存路径')
    
    # 2. 数据与预测配置
    parser.add_argument('--data', type=str, default='custom', help='数据集类型')
    parser.add_argument('--features', type=str, default='M', help='预测任务 (M, S, MS)')
    parser.add_argument('--target', type=str, default='OT', help='目标特征')
    parser.add_argument('--embed', type=str, default='timeF', help='时间特征编码')
    parser.add_argument('--freq', type=str, default='h', help='时间特征频率')
    parser.add_argument('--seq_len', type=int, default=96, help='输入序列长度')
    parser.add_argument('--label_len', type=int, default=48, help='标签长度')
    parser.add_argument('--pred_len', type=int, default=96, help='预测长度')
    parser.add_argument('--inverse', action='store_true', help='是否逆归一化输出', default=False)

    # 3. 模型超参数
    parser.add_argument('--enc_in', type=int, default=7, help='输入变量数')
    parser.add_argument('--dec_in', type=int, default=7, help='解码器输入变量数')
    parser.add_argument('--c_out', type=int, default=7, help='输出维度')
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--d_state', type=int, default=16)
    parser.add_argument('--d_ff', type=int, default=256)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--num_experts', type=int, default=8)
    parser.add_argument('--top_k', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--output_attention', action='store_true', help='是否输出注意力权重')

    # 4. 训练配置
    parser.add_argument('--train_epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=10)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=0.0001)
    parser.add_argument('--loss', type=str, default='MSE')
    parser.add_argument('--lradj', type=str, default='type1')
    parser.add_argument('--lb_weight', type=float, default=0.01, help='负载均衡损失权重')
    parser.add_argument('--use_amp', action='store_true', help='使用混合精度训练', default=False)
    parser.add_argument('--itr', type=int, default=1, help='实验重复次数')
    parser.add_argument('--des', type=str, default='test', help='实验描述')

    # 5. GPU配置
    parser.add_argument('--use_gpu', type=bool, default=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--use_multi_gpu', action='store_true', default=False)
    parser.add_argument('--devices', type=str, default='0')

    args = parser.parse_args()
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    # 确保保存目录存在
    if not os.path.exists('./ablation_study/'):
        os.makedirs('./ablation_study/')

    print(f'>>>>>>> 正在启动消融实验 : {args.model} >>>>>>>>>>>>>>>>>>>>>>>>>>')
    
    exp = Exp_Ablation(args) 
    setting = f"{args.model}_{args.data}_{args.pred_len}_layers{args.e_layers}_dm{args.d_model}"
    
    # 训练
    exp.train(setting=setting)
    
    # 测试
    print(f'>>>>>>> 正在进行测试 : {args.model} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    exp.test(setting=setting)
    
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
