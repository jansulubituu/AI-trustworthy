import torch
import torchvision.transforms as transforms
from PIL import Image
import argparse
import os
import torch.nn.functional as F

from model import MobileNetV2

classes = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')

def load_model(checkpoint_path='./checkpoint/ckpt.pth'):
    if torch.cuda.is_available():
        device = 'cuda'
        print(f'==> GPU detected: {torch.cuda.get_device_name(0)}')
    else:
        device = 'cpu'
        print('==> No GPU detected. Using CPU for inference.')
    
    print('==> Building model..')
    net = MobileNetV2()
    net = net.to(device)
    if device == 'cuda':
        net = torch.nn.DataParallel(net)
        
    print(f'==> Loading checkpoint from {checkpoint_path}..')
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
        
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint['net']
    
    # Fix DataParallel 'module.' prefix issue if loading on CPU
    if not isinstance(net, torch.nn.DataParallel):
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
        state_dict = new_state_dict
        
    net.load_state_dict(state_dict)
    net.eval()
    
    return net, device

def infer(image_path, net, device):
    transform_test = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform_test(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = net(img_tensor)
        probabilities = F.softmax(outputs[0], dim=0)
        _, predicted = outputs.max(1)
        
    class_idx = predicted.item()
    confidence = probabilities[class_idx].item() * 100
    
    return classes[class_idx], confidence

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Inference')
    parser.add_argument('--image', type=str, required=True, help='path to the input image')
    parser.add_argument('--checkpoint', type=str, default='./checkpoint/ckpt.pth', help='path to checkpoint')
    args = parser.parse_args()
    
    try:
        net, device = load_model(args.checkpoint)
        prediction, confidence = infer(args.image, net, device)
        print(f'\nImage: {args.image}')
        print(f'Prediction: {prediction}')
        print(f'Confidence: {confidence:.2f}%')
    except Exception as e:
        print(f"Error: {e}")
