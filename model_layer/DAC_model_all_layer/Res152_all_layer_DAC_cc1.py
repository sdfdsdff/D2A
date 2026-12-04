# Non-fog CD wrapper selected per authors correction.
""" Adapted VGG pytorch model that used as surrogate. """
import torch
from DAC.model import Classifier, DAC50, DAC50_CC3, DAC50_PC3, DAC50_CC2, DAC50_PC2, DAC50_CC1, DAC50_PC1, DAC152_CC1

class Resnet152(torch.nn.Module):

    def __init__(self, checkpoint):
        super(Resnet152, self).__init__()
        backbone = DAC152_CC1()
        self.model = Classifier(backbone, 1000)
        self.model_ema = ModelEmaV2(self.model, decay=0.9999)
        self.model_ema.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        features = []
        for name, module in self.model_ema.module.backbone.named_children():
            if name == 'layer1' or name == 'layer2' or name == 'layer3':
                features.extend(list(module.children()))
            else:
                features.append(module)
        self.features = torch.nn.ModuleList(features)
        self.internal = [ii for ii in range(53)]

    def forward(self, x):
        layers = []
        for ii, model_ in enumerate(self.features):
            if ii in self.internal:
                x = model_(x)
                layers.append(x.clone())
        return layers
