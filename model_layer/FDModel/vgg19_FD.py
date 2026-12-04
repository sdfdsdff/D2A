# Copied from the original project; checkpoint path/device made configurable.
""" Adapted VGG pytorch model that used as surrogate. """
import torchvision.models as models
import torch

class Vgg19(torch.nn.Module):

    def __init__(self, checkpoint):
        super(Vgg19, self).__init__()
        model = models.vgg19(pretrained=True).eval()
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        self.features = list(model.features)
        self.model = torch.nn.ModuleList(self.features)

    def forward(self, x):
        layers = []
        for ii, model_ in enumerate(self.model):
            x = model_(x)
            layers.append(x.clone())
        return layers
