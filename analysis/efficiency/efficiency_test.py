import torch
import torch.nn as nn
import os
from types import SimpleNamespace
import matplotlib.pyplot as plt
from thop import profile
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
torch.backends.cudnn.benchmark = True


from MGTUMamba_JMoE import JMambaMoEForecast


class iTransformer(nn.Module):
    """
    注意：这里改成与 seq_len 无关的版本，避免参数量随 L 变化。
    如果你要保留原版 iTransformer，请不要用于跨 L 公平比较。
    """
    def __init__(self, configs):
        super().__init__()
        self.enc_embedding = nn.Linear(configs.enc_in, configs.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=configs.d_model, nhead=8, dim_feedforward=configs.d_ff,
            dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=configs.e_layers)
        self.head = nn.Linear(configs.d_model, configs.pred_len * configs.enc_in)
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in

    def forward(self, x):
        h = self.enc_embedding(x)   # [B, L, D]
        h = self.encoder(h)
        out = self.head(h[:, -1])    # [B, pred_len * enc_in]
        return out.view(-1, self.pred_len, self.enc_in)


class VanillaTransformer(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.in_proj = nn.Linear(configs.enc_in, configs.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=configs.d_model, nhead=8, dim_feedforward=configs.d_ff,
            dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=configs.e_layers)
        self.head = nn.Linear(configs.d_model, configs.pred_len * configs.enc_in)
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in

    def forward(self, x):
        h = self.in_proj(x)
        h = self.encoder(h)
        out = self.head(h[:, -1])
        return out.view(-1, self.pred_len, self.enc_in)


def measure(model, x, device, min_time=2.0, warmup=30, repeat=20):
    model.to(device).eval()
    x = x.to(device).float()
    B, L, N = x.shape

    with torch.no_grad():
        try:
            flops, _ = profile(model, inputs=(x,), verbose=False)
            flops = flops / 1e9
        except Exception:
            flops = float('nan')
        params = sum(p.numel() for p in model.parameters()) / 1e6

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
    torch.cuda.synchronize()

    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    starter.record()
    with torch.no_grad():
        for _ in range(10):
            _ = model(x)
    ender.record()
    torch.cuda.synchronize()

    rough_time_per_iter = starter.elapsed_time(ender) / 10 / 1000.0
    iters = max(50, int(np.ceil(min_time / max(rough_time_per_iter, 1e-9))))

    times = []
    with torch.no_grad():
        for _ in range(repeat):
            torch.cuda.synchronize()
            starter.record()
            for _ in range(iters):
                _ = model(x)
            ender.record()
            torch.cuda.synchronize()
            total_time = starter.elapsed_time(ender) / 1000.0
            times.append(total_time / iters)

    times = np.array(times)
    med_time = float(np.median(times))
    mean_time = float(times.mean())
    std_time = float(times.std())

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    tokens_per_sec = (B * L) / med_time
    tflops = flops / med_time if not np.isnan(flops) else float('nan')

    return {
        "time": med_time,
        "time_mean": mean_time,
        "time_std": std_time,
        "vram": peak_vram,
        "flops": flops,
        "params": params,
        "throughput": tokens_per_sec,
        "tflops": tflops,
        "iters": iters,
    }


def run():
    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(0)}\n")

    L_list = [96, 336, 720, 1440, 2880, 5760]
    N, P, BS = 64, 96, 32

    cfg = SimpleNamespace(
        seq_len=96,
        pred_len=P,
        enc_in=N,
        d_model=128,
        d_state=16,
        d_ff=256,
        e_layers=3,
        num_experts=8,
        top_k=2,
        mamba_scales=(1, 3, 5, 7),
        dropout=0.0,
        use_norm=True,
        aux_loss_weight=1e-2
    )

    models = {
        "Ours (Mamba)": JMambaMoEForecast,
        "Vanilla Transformer": VanillaTransformer,
        "iTransformer": iTransformer
    }

    res = {k: {
        "time": [],
        "time_mean": [],
        "time_std": [],
        "vram": [],
        "flops": [],
        "params": [],
        "throughput": [],
        "tflops": [],
        "iters": [],
        "latency_per_mparam": []
    } for k in models}

    for L in L_list:
        print(f"\n{'='*100}")
        print(f"L = {L} (BS={BS})")
        print(f"{'='*100}")
        cfg.seq_len = L
        x = torch.randn(BS, L, N)

        for name, Cls in models.items():
            try:
                model = Cls(cfg)

                print(f"\n  {name} - Running adaptive timing...")
                metrics = measure(model, x, device, min_time=2.0)

                latency_norm = metrics["time"] * 1000 / max(metrics["params"], 1e-9)

                res[name]["time"].append(metrics["time"])
                res[name]["time_mean"].append(metrics["time_mean"])
                res[name]["time_std"].append(metrics["time_std"])
                res[name]["vram"].append(metrics["vram"])
                res[name]["flops"].append(metrics["flops"])
                res[name]["params"].append(metrics["params"])
                res[name]["throughput"].append(metrics["throughput"])
                res[name]["tflops"].append(metrics["tflops"])
                res[name]["iters"].append(metrics["iters"])
                res[name]["latency_per_mparam"].append(latency_norm)

                print(f"\n  📊 Results:")
                print(f"     Time: {metrics['time']*1000:7.2f} ms")
                print(f"     Time std: {metrics['time_std']*1000:7.2f} ms")
                print(f"     VRAM: {metrics['vram']:8.1f} MB")
                print(f"     Throughput: {metrics['throughput']/1e3:8.2f}K tok/s")
                print(f"     TFLOPS: {metrics['tflops']:6.2f}")
                print(f"     Params: {metrics['params']:.2f}M")
                print(f"     Param-Norm Latency: {latency_norm:7.2f} ms/M")

                del model
                torch.cuda.empty_cache()

            except RuntimeError as e:
                for k in res[name]:
                    res[name][k].append(float('nan') if k != "iters" else 0)
                print(f"  ❌ {name}: OOM / Error: {str(e)[:80]}")
                torch.cuda.empty_cache()

    print("\n" + "="*100)
    print("Done.")
    print("="*100)


if __name__ == "__main__":
    run()
