# Copied from the original project; checkpoint path/device made configurable.
""" Adapted VGG pytorch model that used as surrogate. """
import torchvision.models as models
import torch

class Dense169(torch.nn.Module):

    def __init__(self, checkpoint):
        super(Dense169, self).__init__()
        self.model = models.densenet169(pretrained=True).eval()
        self.model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        features = list(self.model.features)
        self.features = torch.nn.ModuleList(features)

    def forward(self, x):
        layers = []
        for ii, model_ in enumerate(self.features):
            x = model_(x)
            layers.append(x.clone())
        return layers
