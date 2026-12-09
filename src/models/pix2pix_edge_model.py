"""
pix2pix_edge_model.py : Modele B du projet UrbanMap Gen (Fatima El montassir).

Modele B = Pix2Pix standard (modele A) + perte de contours (filtre de Sobel) dans la
perte du generateur :

    L_G = L_GAN + lambda_L1 * L1(fake_B, real_B) + lambda_edge * L_edge(fake_B, real_B)

    L_edge = moyenne de | Sobel(fake_B) - Sobel(real_B) |

Le filtre de Sobel est applique canal par canal (R, V, B) : les routes d'un plan sont
definies par leur COULEUR (blanc, orange, jaune) sur un fond beige ou vert, donc des
contours calcules sur la seule luminance rateraient une partie des bords de routes.

INSTALLATION (dans le depot junyanz/pytorch-CycleGAN-and-pix2pix) :
    copier ce fichier dans  models/pix2pix_edge_model.py
    entrainer avec           --model pix2pix_edge --lambda_edge 10
    (le nom du modele "pix2pix_edge" est trouve automatiquement par le depot :
     fichier models/<nom>_model.py, classe <Nom sans underscore>Model, ici Pix2PixEdgeModel)

A l'inference, on garde  --model pix2pix  comme pour le modele A : seul le generateur
est charge, le fichier latest_net_G.pth est compatible.

Controle de coherence : avec  --lambda_edge 0, ce modele est identique au modele A.

Code repris : la classe parente Pix2PixModel (depot Pix2Pix, Isola et al.).
La methode backward_G recopie celle du depot en ajoutant le terme de contours.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pix2pix_model import Pix2PixModel


class SobelEdgeLoss(nn.Module):
    """
    Perte L1 entre les cartes de contours de Sobel de deux images.

    Entrees : tenseurs (B, 3, H, W) avec des valeurs dans [-1, 1] (sortie tanh du
    generateur et images normalisees du depot Pix2Pix).
    Sortie  : un scalaire.
    """

    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
        kx = torch.tensor([[-1.0, 0.0, 1.0],
                           [-2.0, 0.0, 2.0],
                           [-1.0, 0.0, 1.0]])
        ky = kx.t()
        # un noyau (gx puis gy) par canal : poids de forme (6, 1, 3, 3), groups = 3
        w = torch.stack([kx, ky]).unsqueeze(1)          # (2, 1, 3, 3)
        self.register_buffer("weight", w.repeat(3, 1, 1, 1))   # (6, 1, 3, 3)

    def contours(self, x):
        """Magnitude du gradient de Sobel, pour chaque canal : (B, 3, H, W)."""
        x = (x + 1.0) / 2.0                              # [-1, 1] -> [0, 1]
        x = F.pad(x, (1, 1, 1, 1), mode="replicate")     # pas de faux bords sur le cadre
        g = F.conv2d(x, self.weight, groups=3)           # (B, 6, H, W)
        b, _, h, w = g.shape
        g = g.view(b, 3, 2, h, w)
        # eps : evite la derivee infinie de sqrt en 0 (zones parfaitement uniformes)
        return torch.sqrt(g[:, :, 0] ** 2 + g[:, :, 1] ** 2 + self.eps)

    def forward(self, fake, real):
        return F.l1_loss(self.contours(fake), self.contours(real))


class Pix2PixEdgeModel(Pix2PixModel):
    """Pix2Pix + perte de contours de Sobel (modele B)."""

    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        parser = Pix2PixModel.modify_commandline_options(parser, is_train)
        if is_train:
            parser.add_argument("--lambda_edge", type=float, default=10.0,
                                help="poids de la perte de contours de Sobel (lambda_e). "
                                     "A regler sur la VALIDATION, jamais sur le test.")
        return parser

    def __init__(self, opt):
        super().__init__(opt)
        if self.isTrain:
            # le depot affiche et sauvegarde les pertes listees dans loss_names
            self.loss_names.append("G_edge")
            self.criterionEdge = SobelEdgeLoss().to(self.device)

    def backward_G(self):
        """Identique a Pix2PixModel.backward_G, avec le terme de contours en plus."""
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)
        pred_fake = self.netD(fake_AB)
        self.loss_G_GAN = self.criterionGAN(pred_fake, True)
        self.loss_G_L1 = self.criterionL1(self.fake_B, self.real_B) * self.opt.lambda_L1
        self.loss_G_edge = self.criterionEdge(self.fake_B, self.real_B) * self.opt.lambda_edge
        self.loss_G = self.loss_G_GAN + self.loss_G_L1 + self.loss_G_edge
        self.loss_G.backward()
