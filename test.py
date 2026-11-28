import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2
from dataloader import get_cifar10
from utils import *
from quantize import *
import argparse
import wandb

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Quantization')
    parser.add_argument('--weight_quant_bits', type=int, default=8, help='Bits to quantize the weights')
    parser.add_argument('--activation_quant_bits', type=int, default=8, help='Activation quantization bits')
    parser.add_argument('--wandb_project', type=str, default='mobilenetv2-cifar10-compression', help='W&B project for compression runs')

    args = parser.parse_args()
    run = wandb.init(
        project=args.wandb_project,
        config={
            'model': 'MobileNetV2',
            'dataset': 'CIFAR-10',
            'weight_quant_bits': args.weight_quant_bits,
            'activation_quant_bits': args.activation_quant_bits,
            'calibration_batches': 101,
            'quantization': 'per-tensor post-training fake quantization',
        },
    )
    train_loader, test_loader = get_cifar10(batchsize=2)

    # Match the MobileNetV2 architecture and checkpoint saved by main.py.
    model = mobilenet_v2(weights=None, num_classes=10)
    model.load_state_dict(
        torch.load('./checkpoints/mobilenet_v2_cifar10.pth', map_location=device, weights_only=True)
    )

    model.to(device)
    model.eval()
    test_acc = evaluate(model, test_loader, device)
    print(f"Test Acc={test_acc:.2f}%")

    # Perform fake quantization.
    weight_quantize_bits = args.weight_quant_bits
    act_quantize_bits = args.activation_quant_bits

    swap_to_quant_modules(
        model,
        weight_bits=weight_quantize_bits,
        act_bits=act_quantize_bits,
        activations_unsigned=True
    )
    model.to(device)

    with torch.no_grad():
        for i, (x, _) in enumerate(train_loader):
            x = x.to(device)
            model(x)
            if i >= 100:  # calibration on batches 0 through 100
                break

    freeze_all_quant(model)
    quantize_test_acc = evaluate(model, test_loader, device)
    print(f"Quantized Test Acc={quantize_test_acc:.2f}%")

    print_compression(
        model,
        weight_bits=weight_quantize_bits,
        act_bits=act_quantize_bits
    )

    fp32_size = model_size_bytes_fp32(model)
    quantized_size = model_size_bytes_quant(model, weight_bits=weight_quantize_bits)
    metadata_size = quantization_metadata_bytes(model)
    weight_compression_ratio = fp32_size / max(quantized_size, 1)
    activation_payload_ratio = 32.0 / act_quantize_bits
    activation_quantizer_count = sum(
        1 for module in model.modules() if isinstance(module, ActFakeQuant)
    )

    run.log({
        'baseline_test_accuracy': test_acc,
        'quantized_test_accuracy': quantize_test_acc,
        'accuracy_drop_percentage_points': test_acc - quantize_test_acc,
        'fp32_parameter_size_mb': fp32_size / (1024 * 1024),
        'estimated_quantized_size_mb': quantized_size / (1024 * 1024),
        'quantization_metadata_bytes': metadata_size,
        'weight_compression_ratio_including_metadata': weight_compression_ratio,
        'theoretical_activation_payload_reduction': activation_payload_ratio,
        'activation_quantizer_count': activation_quantizer_count,
    })
    print(f'W&B run: {run.url}')
    wandb.finish()


