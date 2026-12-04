import torch
import torchvision
from generator import GeneratorResnet
import pandas as pd


# Load a particular generator
def load_gan_CDA(args, domain):
    if domain[-5:] == 'incv3':
        netG = GeneratorResnet(inception=True)
    else:
        netG = GeneratorResnet()

    if args.RN and args.DA:
        save_checkpoint_suffix = 'BIA+RN+DA'
    elif args.RN:
        save_checkpoint_suffix = 'BIA+RN'
    elif args.DA:
        save_checkpoint_suffix = 'BIA+DA'
    else:
        save_checkpoint_suffix = 'BIA'

    print('Substitute Model: {} \t RN: {} \t DA: {} \tSaving instance: {}'.format(args.model_type,
                                                                                  args.RN,
                                                                                  args.DA,
                                                                                  args.epochs))

    # netG.load_state_dict(torch.load(
    #     'saved_models/{}/netG_{}_{}_vgg19_scnorm_maxpool4+shot_noise_maxpool1.pth'.format(args.model_type, save_checkpoint_suffix, args.epochs),weights_only=True))
    netG.load_state_dict(torch.load('/nfs/BIA/CDA/saved_models/netG_-1_img_dense169_0_rl.pth', weights_only=True))
    # netG.load_state_dict(torch.load('/nfs/BIA/TransferAttack/transferattack/generation/saved_models/netG_-1_img_vgg16_imagenet_0_rl.pth', weights_only=True))
    return netG
