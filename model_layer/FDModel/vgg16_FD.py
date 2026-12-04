# Copied from the original project; checkpoint path/device made configurable.
""" Adapted VGG pytorch model that used as surrogate. """
import torchvision.models as models
import torch
from torch import nn

class Vgg16(torch.nn.Module):

    def __init__(self, checkpoint):
        super(Vgg16, self).__init__()
        self.vgg = models.vgg16(pretrained=True).eval()
        self.vgg.classifier[6] = nn.Linear(self.vgg.classifier[6].in_features, 1000)
        self.vgg.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        self.features = list(self.vgg.features)
        self.model = torch.nn.ModuleList(self.features)

    def forward(self, x):
        layers = []
        for ii, model_ in enumerate(self.model):
            x = model_(x)
            layers.append(x.clone())
        x = self.vgg.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.vgg.classifier(x)
        layers.append(x.clone())
        return layers
