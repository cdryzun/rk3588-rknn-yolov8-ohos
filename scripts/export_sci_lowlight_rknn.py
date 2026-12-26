import os
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort
from rknn.api import RKNN


class EnhanceNetwork(nn.Module):
    def __init__(self, layers=1, channels=3):
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList([self.conv for _ in range(layers)])
        self.out_conv = nn.Sequential(
            nn.Conv2d(channels, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        fea = self.in_conv(x)
        for conv in self.blocks:
            fea = fea + conv(fea)
        fea = self.out_conv(fea)
        # Pure NPU ops only (Conv/Relu/Add/Sigmoid/Clip) — ZERO Div op!
        return torch.clamp(fea + x, 0.06, 1.0)


raw = torch.load("/tmp/sci_convert/medium.pt", map_location="cpu")
enhance = EnhanceNetwork(layers=1, channels=3)
mapped = {k[len("enhance."):]: v for k, v in raw.items() if k.startswith("enhance.")}
missing, _ = enhance.load_state_dict(mapped, strict=False)
assert not missing
model = enhance.eval()

size = 320
dummy = torch.rand(1, 3, size, size, dtype=torch.float32)
onnx_path = "/tmp/sci_convert/sci_medium_pure_npu_320.onnx"
rknn_path = "/tmp/sci_convert/sci_medium_illum_320_rk3588_fp16.rknn"

torch.onnx.export(
    model, dummy, onnx_path, opset_version=12,
    input_names=["input"], output_names=["illu"], do_constant_folding=True
)

rng = np.random.default_rng(42)
dark_u8 = rng.integers(10, 41, size=(1, size, size, 3), dtype=np.uint8)
dark_nchw = np.transpose(dark_u8.astype(np.float32) / 255.0, (0, 3, 1, 2))
ort_out = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"]).run(None, {"input": dark_nchw})[0]

rknn = RKNN(verbose=False)
assert rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3588", optimization_level=3) == 0
assert rknn.load_onnx(model=onnx_path) == 0
assert rknn.build(do_quantization=False) == 0
assert rknn.export_rknn(rknn_path) == 0
assert rknn.init_runtime() == 0
rknn_out = rknn.inference(inputs=[dark_u8], data_format="nhwc")[0]
diff = np.abs(rknn_out - ort_out)
print(f"PureNPU320 shape={rknn_out.shape}, illu_mean={rknn_out.mean():.4f}, max_diff={diff.max():.5f}, mean_diff={diff.mean():.5f}")
rknn.release()
print(f"Exported: {rknn_path} ({os.path.getsize(rknn_path)} bytes)")
